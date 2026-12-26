"""X08 engineering environment only. Click-response model, finite horizon, not historical rewards."""

from kuai_trace import response_class
from pathlib import Path
from types import SimpleNamespace
import csv, tarfile, itertools, collections, torch, hashlib
from boot import need, sha, read


def build(raw, folder, seed, train_size, action_count, horizon):
    need(
        sha(raw) == read(Path(__file__).with_name("full_sources.json"))["KS"]["sha"],
        "KS_SOURCE",
    )
    with tarfile.open(raw, "r|gz") as archive:
        entry = next(
            i for i in archive if i.name.endswith("/log_standard_4_08_to_4_21_pure.csv")
        )
        reader = csv.DictReader(
            x.decode("utf-8-sig") for x in archive.extractfile(entry)
        )
        rows = sorted(itertools.islice(reader, 10000), key=lambda x: int(x["time_ms"]))
    users = {}
    items = {}
    history = collections.defaultdict(list)
    cases = []
    for _, block in itertools.groupby(rows, key=lambda x: int(x["time_ms"])):
        pending = []
        for x in block:
            u = users.setdefault(x["user_id"], len(users) + 1)
            i = items.setdefault(x["video_id"], len(items) + 1)
            if len(history[u]) >= 8:
                cases.append((u, history[u][-8:], i, int(x["is_click"])))
            pending.append((u, i, int(x["is_click"])))
        for u, i, v in pending:
            history[u].append((i, v))
        if len(cases) >= train_size:
            break
    need(len(cases) >= train_size and horizon > 0 and action_count >= 2, "TRAIN")
    actions = [
        i for i, n in collections.Counter(z[2] for z in cases).most_common(action_count)
    ]
    need(len(actions) == action_count, "CATALOG")
    args = SimpleNamespace(
        model_path="",
        loss="bce",
        l2_coef=0.0,
        user_latent_dim=8,
        item_latent_dim=8,
        enc_dim=8,
        attn_n_head=2,
        transformer_d_forward=16,
        transformer_n_layer=1,
        scorer_hidden_dims=[16],
        state_hidden_dims=[16],
        dropout_rate=0.0,
    )
    stats = dict(
        user_feature_dims={},
        item_feature_dims={},
        n_user=len(users),
        n_item=len(items),
        feedback_type=["is_click"],
        feedback_size=1,
        max_seq_len=8,
    )

    def feed(batch, serve):
        return dict(
            user_id=torch.tensor([r[0] for r in batch]),
            item_id=torch.tensor([actions if serve else [r[2]] for r in batch]),
            history=torch.tensor([[i for i, c in r[1]] for r in batch]),
            history_is_click=torch.tensor([[float(c) for i, c in r[1]] for r in batch]),
        )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = response_class(folder)(args, stats, torch.device("cpu"))
        for j in range(0, len(cases), 32):
            batch = cases[j : j + 32]
            if len(batch) == 1:
                batch = cases[-2:]
            model.zero_grad()
            pred = model.get_forward(feed(batch, False))["preds"].flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                pred, torch.tensor([float(z[3]) for z in batch])
            )
            need(torch.isfinite(loss), "NAN")
            loss.backward()
            with torch.no_grad():
                for param in model.parameters():
                    if param.grad is not None:
                        param.add_(param.grad, alpha=-0.01)
    model.eval()
    h = hashlib.sha256(
        repr((seed, actions, horizon, sha(Path(__file__)), cases)).encode()
    )
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode() + v.detach().numpy().tobytes())

    class Environment:
        signature = h.hexdigest()

        def __init__(self):
            self.rng = torch.Generator().manual_seed(seed + 1)
            self.t = 0
            self.u = 0
            self.hist = []

        @torch.no_grad()
        def observe(self):
            out = model.get_forward(feed([(self.u, self.hist)], True))
            self.probs = out["preds"].flatten().sigmoid()
            return out["state"].flatten()

        def reset(self):
            self.u, hist, *_ = cases[
                int(torch.randint(len(cases), (1,), generator=self.rng))
            ]
            self.hist = list(hist)
            self.t = 0
            return self.observe()

        def step(self, a):
            need(
                a.shape == (len(actions),)
                and (a >= 0).all()
                and abs(float(a.sum()) - 1) < 1e-5,
                "ACTION",
            )
            j = int(torch.multinomial(a, 1, generator=self.rng))
            click = int(torch.rand((), generator=self.rng) < self.probs[j])
            self.hist = self.hist[1:] + [(actions[j], click)]
            self.t += 1
            return self.observe(), float(click), self.t == horizon, False

        def state_dict(self):
            return dict(t=self.t, u=self.u, hist=self.hist, rng=self.rng.get_state())

        def load_state_dict(self, d):
            self.u, self.t, self.hist = d["u"], d["t"], d["hist"]
            self.rng.set_state(d["rng"])
            if self.hist:
                self.observe()

    return Environment
