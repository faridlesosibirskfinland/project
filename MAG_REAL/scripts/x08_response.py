"""X08 conditional KuaiSim response model. Does not confer release approval."""

from collections import defaultdict, deque, Counter
from itertools import groupby
import hashlib
from pathlib import Path
from types import SimpleNamespace
import torch as T
import numpy as np
from boot import need, sha, read
from ctr_full_block import _check, _file_sha
from thesis import digest
from kuai_trace import response_class
from study_masks import temporal
from policy_evaluation import actor_hash

COUNTS = {
    "log_standard_4_08_to_4_21_pure.csv": 1141112,
    "log_standard_4_22_to_5_08_pure.csv": 295497,
    "log_random_4_22_to_5_08_pure.csv": 1186059,
}


def read_archive(path, stop):
    from full_core import full_rows

    pin = read(Path(__file__).with_name("full_sources.json"))["KS"]
    need(_file_sha(path, stop) == pin["sha"], "KS_SOURCE")
    data = np.empty((sum(COUNTS.values()), 4), np.int64)
    counts = Counter()
    for j, (name, r) in enumerate(full_rows(path, "KS", stop)):
        counts[name] += 1
        need(counts[name] <= COUNTS[name] and r["is_click"] in ("0", "1"), "KS_COUNT")
        data[j] = int(r["time_ms"]), int(r["user_id"]), int(r["video_id"]), int(r["is_click"])
    need(counts == COUNTS and _file_sha(path, stop) == pin["sha"], "KS_LOGS")
    return data


def windows(data, length, stop):
    """Fixed origins. No event at or after the second cut affects fit or calibration."""
    need(
        data.ndim == 2
        and data.shape[1] == 4
        and data.dtype == np.int64
        and (data >= 0).all()
        and (data[:, 3] <= 1).all()
        and type(length) is int
        and length > 0,
        "KS_ROWS",
    )
    labels, info = temporal(data[:, 0])
    train = data[labels == 0]
    users, items = ({int(x): j + 1 for j, x in enumerate(np.unique(train[:, col]))} for col in (1, 2))
    need(len(items) > 1, "KS_CATALOG")
    # Compact int arrays instead of retaining millions of Python history objects.
    cases = [np.empty((n, 3 + length * 2), np.int32) for n in info["counts"][:2]]
    history = defaultdict(lambda: deque(maxlen=2 * length))
    sizes = [0, 0]
    for stamp, tied in groupby(np.argsort(data[:, 0], kind="stable"), key=lambda i: data[i, 0]):
        _check(stop)
        if stamp >= info["cuts"][1]:
            break
        phase = int(stamp >= info["cuts"][0])
        updates = []
        for idx in tied:
            _, u, i, y = data[idx]
            if u not in users or i not in items:
                continue
            uid, iid = users[u], items[i]
            h = history[uid]
            if len(h) == 2 * length:
                cases[phase][sizes[phase]] = (uid, iid, y, *h)
                sizes[phase] += 1
            updates.append((uid, iid, y))
        # Ties enter subsequent histories together in original file order.
        for uid, iid, y in updates:
            history[uid].extend((iid, y))
    need(min(sizes) > 0, "KS_EMPTY")
    return (
        tuple(c[:n] for c, n in zip(cases, sizes, strict=True)),
        list(items),
        len(users),
        dict(info, eligible=sizes),
    )


def feed(x, items=None):
    batch = T.as_tensor(x, dtype=T.long)
    return dict(
        user_id=batch[:, 0],
        item_id=batch[:, 1:2] if items is None else items,
        history=batch[:, 3::2],
        history_is_click=batch[:, 4::2].float(),
    )


def calibration(p, y, base, limits):
    """Fixed-width bins. Require predictive skill against a past-only intercept."""
    need(
        set(limits) == {"bins", "max_ece", "min_coverage"}
        and type(limits["bins"]) is int
        and 2 <= limits["bins"] <= 100
        and 0 <= limits["max_ece"] < 1
        and 0 < limits["min_coverage"] <= 1,
        "KS_CALIBRATION_SETTINGS",
    )
    need(
        p.ndim == 1
        and p.shape == y.shape
        and len(p) > 0
        and 0 < base < 1
        and np.all((0 <= p) & (p <= 1))
        and set(y) == {0, 1},
        "KS_PROBABILITY",
    )
    ids = np.minimum((p * limits["bins"]).astype(int), limits["bins"] - 1)
    records = []
    for i in np.unique(ids):
        selected = ids == i
        records.append(
            dict(
                bin=int(i),
                n=int(selected.sum()),
                prediction=float(p[selected].mean()),
                observed=float(y[selected].mean()),
            )
        )
    ece = sum(r["n"] * abs(r["prediction"] - r["observed"]) for r in records) / len(p)
    return dict(
        bins=records, ece=ece, brier=float(np.mean((p - y) ** 2)), baseline=float(np.mean((base - y) ** 2))
    )


def fit(data, folder, cfg, limits, stop, *, max_bytes):
    need(set(cfg) == {"history", "epochs", "batch", "seed", "lr", "architecture"}, "KS_PARAMETERS")
    h = cfg["history"]
    batch = cfg["batch"]
    args = cfg["architecture"]
    need(
        type(h) is int
        and type(batch) is int
        and type(cfg["epochs"]) is int
        and batch > 0
        and h > 0
        and cfg["epochs"] > 0
        and 0 < cfg["lr"] < 1,
        "KS_FIT",
    )
    need(
        set(args)
        == {
            "user_latent_dim",
            "item_latent_dim",
            "enc_dim",
            "attn_n_head",
            "transformer_d_forward",
            "transformer_n_layer",
            "state_hidden_dims",
            "dropout_rate",
        },
        "KS_ARCHITECTURE",
    )
    need((1024 + 16 * h) * len(data) <= max_bytes <= 8 * 2**30, "KS_INPUT_MEMORY")
    (train, valid), actions, n, info = windows(data, h, stop)
    d = args["enc_dim"]
    reserve = 32 * (
        (n + 1) * args["user_latent_dim"]
        + (len(actions) + 1) * args["item_latent_dim"]
        + batch * h * (h + d + args["transformer_d_forward"]) * args["transformer_n_layer"] * 8
    )
    need(reserve + train.nbytes + valid.nbytes + data.nbytes <= max_bytes, "KS_MODEL_MEMORY")
    stats = dict(
        user_feature_dims={},
        item_feature_dims={},
        n_user=n,
        n_item=len(actions),
        feedback_type=["is_click"],
        feedback_size=1,
        max_seq_len=h,
    )
    settings = SimpleNamespace(
        **args, scorer_hidden_dims=args["state_hidden_dims"], model_path="", loss="bce", l2_coef=0.0
    )
    with T.random.fork_rng(devices=[]):
        T.default_generator.manual_seed(cfg["seed"])
        model = response_class(folder)(settings, stats, T.device("cpu"))
        opt = T.optim.Adam(model.parameters(), lr=cfg["lr"])
        for _ in range(cfg["epochs"]):
            order = T.randperm(len(train)).numpy()
            for j in range(0, len(order), batch):
                _check(stop)
                part = train[order[j : j + batch]]
                opt.zero_grad()
                logits = model.get_forward(feed(part))["preds"].flatten()
                loss = T.nn.functional.binary_cross_entropy_with_logits(
                    logits, T.tensor(part[:, 2], dtype=T.float32)
                )
                need(T.isfinite(loss).item(), "KS_LOSS")
                loss.backward()
                opt.step()
    model.eval().requires_grad_(False)
    before = actor_hash(model)
    probs = np.empty(len(valid), np.float64)
    with T.no_grad():
        for j in range(0, len(valid), batch):
            _check(stop)
            probs[j : j + batch] = (
                model.get_forward(feed(valid[j : j + batch]))["preds"].flatten().sigmoid().numpy()
            )
    need(actor_hash(model) == before, "KS_CALIBRATION_CHANGED_MODEL")
    report = calibration(probs, valid[:, 2], float(train[:, 2].mean()), limits)
    report.update(coverage=len(valid) / info["counts"][1], split=info, weights=before)
    report["suitable"] = bool(
        report["ece"] <= limits["max_ece"]
        and report["brier"] < report["baseline"]
        and report["coverage"] >= limits["min_coverage"]
    )
    key = digest(
        [
            cfg,
            limits,
            actions,
            report,
            sha(Path(__file__)),
            sha(Path(__file__).with_name("kuai_trace.py")),
            hashlib.sha256(train.tobytes()).hexdigest(),
        ]
    )
    return report, Simulator(model, train, actions, key, report["suitable"])


class Simulator:
    def __init__(self, model, starts, actions, key, suitable):
        self.model = model
        self.starts = starts
        self.action_ids = tuple(actions)
        self.signature = key
        self.suitable = suitable

    def __call__(self, seed):
        need(self.suitable, "KS_CALIBRATION_FAILED")
        return Episode(self, seed)


class Episode:
    def __init__(self, world, seed):
        self.world = world
        self.seed = seed
        self.action_ids = world.action_ids
        self.signature = world.signature
        self.rng = T.Generator().manual_seed(seed)
        self.current = None
        self.t = 0

    @T.no_grad()
    def observe(self):
        x = self.current[None, :]
        output = self.world.model.get_forward(feed(x, T.arange(1, len(self.action_ids) + 1)[None, :]))
        self.probs = output["preds"].flatten().sigmoid()
        need(T.isfinite(self.probs).all(), "KS_RESPONSE")
        return output["state"].flatten()

    def reset(self):
        starts = self.world.starts
        self.current = starts[int(T.randint(len(starts), (1,), generator=self.rng))].copy()
        self.current[1:3] = 0
        self.t = 0
        return self.observe()

    def step(self, action):
        need(
            self.current is not None
            and self.t < 50
            and action.shape == self.probs.shape
            and (action >= 0).all()
            and abs(float(action.sum()) - 1) < 1e-5,
            "KS_ACTION",
        )
        # Consume exactly two uniform variates per step across all policies.
        pick, draw = T.rand(2, dtype=T.float64, generator=self.rng)
        cdf = action.double().cumsum(0)
        idx = int(T.searchsorted(cdf, pick * cdf[-1], right=True))
        click = int(draw < self.probs[idx])
        self.current[3:-2] = self.current[5:].copy()
        self.current[-2:] = idx + 1, click
        self.t += 1
        return self.observe(), float(click), self.t == 50, False

    def state_dict(self):
        return dict(
            t=self.t,
            seed=self.seed,
            rng=self.rng.get_state(),
            current=None if self.current is None else T.tensor(self.current),
        )

    def load_state_dict(self, d):
        need(self.seed == d["seed"] and 0 <= d["t"] <= 50, "KS_RESTORE")
        self.rng.set_state(d["rng"])
        self.t = d["t"]
        self.current = None if d["current"] is None else d["current"].numpy().copy()
        if self.current is not None:
            self.observe()


def scenarios(training, validation, final):
    """Call before any policy is evaluated. Bind the same starts to all arms."""
    need(training and len(validation) == len(final) == 1000, "KS_START_COUNT")
    seeds = [*training, *validation, *final]
    need(
        all(type(s) is int and 0 <= s < 2**32 for s in seeds) and len(set(seeds)) == len(seeds),
        "KS_START_OVERLAP",
    )
    return digest([training, validation, final, 50, 0.99])


@T.no_grad()
def compare(world, agent, training, validation, final, phase, output, freeze_sha, stop):
    from policy_evaluation import evaluate
    from ctr_full_block import _atomic_json

    schedule = scenarios(training, validation, final)
    need(
        phase in ("validation", "final")
        and agent.env.signature == world.signature
        and agent.env.seed in training
        and agent.gamma == 0.99,
        "KS_POLICY_IDENTITY",
    )
    seeds = validation if phase == "validation" else final
    root = Path(output) / schedule / phase
    ddpg = evaluate(
        agent,
        world,
        simulator_sha=world.signature,
        action_ids=world.action_ids,
        training_seeds=training,
        seeds=seeds,
        horizon=50,
        freeze_sha=freeze_sha,
        directory=root,
        stop=stop,
    )
    result = {"DDPG": ddpg["episodes"]}
    for name in ("UniformPolicy", "MyopicPolicy"):
        records = []
        for seed in seeds:
            _check(stop)
            path = root / ddpg["binding"] / name / (str(seed) + ".json")
            if path.exists():
                row = read(path)
                record = row["episode"]
                need(
                    record["seed"] == seed and row["sha"] == digest([ddpg["binding"], name, record]),
                    "KS_TRAJECTORY_CHANGED",
                )
            else:
                env = world(seed)
                env.reset()
                clicks = []
                for _ in range(50):
                    _check(stop)
                    pi = T.ones_like(env.probs) / len(env.probs)
                    if name == "MyopicPolicy":
                        pi.zero_()
                        pi[env.probs.argmax()] = 1
                    _, reward, done, truncated = env.step(pi)
                    clicks.append(reward)
                need(done and not truncated, "KS_HORIZON")
                record = dict(
                    seed=seed,
                    length=len(clicks),
                    reward=sum(clicks),
                    discounted=sum(v * 0.99**i for i, v in enumerate(clicks)),
                    terminal=done,
                    truncated=False,
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                _atomic_json(path, dict(episode=record, sha=digest([ddpg["binding"], name, record])))
            records.append(record)
        result[name] = records
    return dict(binding=ddpg["binding"], schedule=schedule, episodes=result)
