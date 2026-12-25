"""Small CPU KuaiSim click-response trace for engineering checks only."""

import ast, collections, csv, hashlib, itertools, json, tarfile
from types import SimpleNamespace
import torch
from boot import need


def response_class(folder):
    # Only reviewed classes/methods of upstream 2ae32aa. No module-level code,
    # checkpoint loading, decorators, imports, or optimizer from the download.
    space = dict(torch=torch, nn=torch.nn, get_regularization=lambda *modules: 0.0)
    for file, name, pin, methods in [
        (
            "general",
            "BaseModel",
            "5ea533cb192aba1aa5c7f2adbb8e0977148786e1689a14f32365ef949c8e7266",
            "get_regularization",
        ),
        (
            "components",
            "DNN",
            "5154eee45f9ca081a984d904a5ffd3206e1ab35b46605e6b744a2c06cc54763a",
            "forward",
        ),
        (
            "KRMBUserResponse",
            "KRMBUserResponse",
            "f3866bb3bac8eebb814ea40963dc914103dcc6838afdcd01aedf3870c7d09ddd",
            "_define_params set_behavior_hyper_weight get_forward encode_state get_user_encoding get_item_encoding get_response_embedding get_pointwise_scores",
        ),
    ]:
        code = (folder / (file + ".py.src")).read_bytes()
        need(hashlib.sha256(code).hexdigest() == pin, "MODEL_PIN")
        (cls,) = [
            c
            for c in ast.parse(code).body
            if isinstance(c, ast.ClassDef) and c.name == name
        ]
        selected = set(methods.split()) | {"__init__"}
        cls.body = [
            m
            for m in cls.body
            if isinstance(m, ast.FunctionDef)
            and m.name in selected
            and not m.decorator_list
        ]
        need(len(cls.body) == len(selected) and not cls.decorator_list, "MODEL_LAYOUT")
        exec(compile(ast.Module(body=[cls], type_ignores=[]), file, "exec"), space)
    return space["KRMBUserResponse"]


def trace(folder, out, raw, check):
    with tarfile.open(raw, "r|gz") as archive:
        item = next(
            i
            for i in archive
            if i.name == "KuaiRand-Pure/data/log_standard_4_08_to_4_21_pure.csv"
        )
        reader = csv.DictReader(
            s.decode("utf-8-sig") for s in archive.extractfile(item)
        )
        rows = sorted(itertools.islice(reader, 10000), key=lambda r: int(r["time_ms"]))
    users, items = {}, {}
    logs = collections.defaultdict(list)
    cases = []
    for r in rows:
        u, v = r["user_id"], r["video_id"]
        users.setdefault(u, len(users) + 1)
        items.setdefault(v, len(items) + 1)
        hist = logs[u]
        if hist and hist[-1]["time_ms"] == r["time_ms"]:
            continue
        if len(hist) >= 8:
            cases.append((r, hist[-8:]))
        hist.append(r)
    train = cases[:256]
    test = [
        pair for pair in cases if int(pair[0]["time_ms"]) > int(train[-1][0]["time_ms"])
    ][:32]
    actions = list(dict.fromkeys(r["video_id"] for r, h in test + train))[:64]
    need(len(test) == 32 and len(actions) >= 5, "TRACE_SIZE")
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

    def feed(batch, serve=False, shift=False):
        histories = [h[1:] + [r] if shift else h for r, h in batch]
        return dict(
            user_id=torch.tensor([users[r["user_id"]] for r, h in batch]),
            item_id=torch.tensor(
                [
                    [items[v] for v in actions] if serve else [items[r["video_id"]]]
                    for r, h in batch
                ]
            ),
            history=torch.tensor(
                [[items[t["video_id"]] for t in h] for h in histories]
            ),
            history_is_click=torch.tensor(
                [[float(t["is_click"]) for t in h] for h in histories]
            ),
        )

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(52)
        model = response_class(folder)(args, stats, torch.device("cpu"))
        # Plain SGD avoids optional optimizer/compiler packages on Windows.
        for i in range(0, 256, 32):
            check()
            batch = train[i : i + 32]
            model.zero_grad()
            logits = model.get_forward(feed(batch))["preds"].flatten()
            y = torch.tensor([float(r["is_click"]) for r, h in batch])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            need(torch.isfinite(loss).item(), "TRACE_LOSS")
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-0.01)
        model.eval()
        with torch.no_grad():
            res = model.get_forward(feed(test, True))
            nxt = model.get_forward(feed(test, True, True))["state"]
    h = hashlib.sha256()
    for k, t in sorted(model.state_dict().items()):
        h.update(k.encode() + t.detach().cpu().numpy().tobytes())
    desc = dict(
        source="KuaiSim",
        version="2ae32aa KRMBUserResponse click-only CPU technical",
        weights_sha256=h.hexdigest(),
        video_ids=actions,
        seed=52,
        training=256,
        cutoff=train[-1][0]["time_ms"],
        first_trace=test[0][0]["time_ms"],
    )
    (out / "kuaisim.json").write_bytes(json.dumps(desc).encode())
    with (out / "transitions.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "user_id video_id time_ms state nextstate immediate reward".split()
        )
        for i, (r, _) in enumerate(test):
            arrays = [
                json.dumps(t[i].flatten().tolist(), allow_nan=False)
                for t in (res["state"], nxt, res["preds"].sigmoid())
            ]
            writer.writerow(
                [r["user_id"], r["video_id"], r["time_ms"], *arrays, r["is_click"]]
            )
