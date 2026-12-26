"""Offline Q5. Arguments: asset directory (P5, KBRD, kg4.zip, t5, issue5.zip), output JSON."""

import sys, ast, io, re, json, zipfile, types, hashlib
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from check_q4 import get, need, sha, arrhash, T, np
from research_core import codebook
from transformers import T5Config, T5Tokenizer, T5ForConditionalGeneration
from safetensors.torch import load_file
from torch import nn
import torch.nn.functional as F

assets = Path(sys.argv[1])
sources = json.loads(Path("MAG_REAL/science/q4_sources.json").read_text())
rows = []


def record(t, p, m, check, inputs, **kw):
    print(t, p, m, check, kw, flush=True)
    rows.append(dict(task=t, profile=p, method=m, check=check, input=inputs, **kw))


def source(m, path):
    file = assets / m / path
    need(sha(file) == sources[m]["sha256"][path], "SOURCE")
    return file.read_text()


def mod(name, code):
    a = types.ModuleType(name)
    sys.modules[name] = a
    exec(compile(code, name, "exec"), vars(a))
    return a


def step(net, loss):
    opt = T.optim.SGD(net.parameters(), lr=0.01)
    opt.zero_grad()
    loss.backward()
    assert T.isfinite(loss) and all(
        T.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None
    )
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
    opt.step()


def decode(model, enc, catalog):
    # exact conditional log-likelihood, independent of teacher-forced training labels
    from transformers.modeling_outputs import BaseModelOutput

    codes = list(catalog.values())
    assert len(set(codes)) == len(codes) >= 3
    with T.no_grad():
        batch = T.tensor(
            [list(c) + [1] + [-100] * (max(map(len, codes)) - len(c)) for c in codes]
        )

        def predict(ids):
            return model(
                attention_mask=T.ones(len(ids), enc.size(1), dtype=T.long),
                encoder_outputs=BaseModelOutput(
                    last_hidden_state=enc.expand(len(ids), -1, -1)
                ),
                decoder_input_ids=ids,
                use_cache=False,
            ).logits.log_softmax(-1)

        shifted = T.cat(
            [T.zeros(len(batch), 1, dtype=T.long), batch[:, :-1].clamp_min(0)], 1
        )
        scores = (
            predict(shifted)
            .gather(-1, batch.clamp_min(0).unsqueeze(-1))
            .squeeze(-1)
            .masked_fill(batch == -100, 0)
            .sum(1)
        )
        assert T.isfinite(scores).all()
        for i in scores.topk(3).indices.tolist():
            seq = shifted[i : i + 1]
            total = sum(
                predict(seq[:, : j + 1])[0, -1, int(token)]
                for j, token in enumerate(batch[i])
                if token >= 0
            )
            T.testing.assert_close(total, scores[i], atol=2e-4, rtol=1e-5)


def amazon():
    root = assets / "t5"
    for file, digest in zip(
        ("config.json", "model.safetensors", "spiece.model"),
        (
            "530e25060e3a8d5f7b0fcf53bfea9f3601165161f3b1914676e98d97cf07bcf1",
            "bd944e5f1b3ad9b70dd9d00010a517059e19265671076b8b0a4a58d9491842bc",
            "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
        ),
    ):
        need(sha(root / file) == digest, "T5")
    code = (
        source("P5", "src/modeling_p5.py")
        .replace("head_mask=head_mask[i]", "layer_head_mask=head_mask[i]")
        .replace(
            "position_bias = layer_outputs[2]",
            "position_bias = layer_outputs[2 if use_cache else 1]",
        )
    )
    template = ast.literal_eval(
        source("P5", "src/all_amazon_templates.py")
        .splitlines()[292]
        .split("=", 1)[1]
        .strip()
    )
    P5 = mod("author_p5", code).P5
    tok = T5Tokenizer(str(root / "spiece.model"), legacy=True)
    for p in ["AB", "AS", "AT"]:
        T.manual_seed(19)
        d = get(p, "P5")
        hist = {}
        for i, (seq, time) in enumerate(zip(d["seq"], d["clock"])):
            mask = (seq >= 0) & (time < time.max())
            if mask.sum() >= 2 and np.all(np.diff(time[mask]) > 0):
                hist[i] = list(map(int, seq[mask]))
        u = max(hist, key=lambda i: len(hist[i]))
        h = hist[u]
        catalog = sorted(set(sum(list(hist.values()), [])))[:16]
        model = P5(T5Config.from_pretrained(root, local_files_only=True)).eval()
        miss, extra = model.load_state_dict(
            load_file(root / "model.safetensors"), strict=False
        )
        assert set(miss) == set(
            "encoder.embed_tokens.weight encoder.whole_word_embeddings.weight decoder.embed_tokens.weight lm_head.weight".split()
        ) and extra == [
            "decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight"
        ]
        model.tie_weights()
        assert all(
            x.weight is model.shared.weight
            for x in (
                model.encoder.embed_tokens,
                model.decoder.embed_tokens,
                model.lm_head,
            )
        )
        model.requires_grad_(False)
        word = model.encoder.whole_word_embeddings.requires_grad_(True)
        ids = tok(
            template.format(u, " , ".join(map(str, h[:-1]))), return_tensors="pt"
        ).input_ids
        w = T.tensor(
            [[int(x.startswith("▁")) for x in tok.convert_ids_to_tokens(ids[0])]]
        ).cumsum(1)
        w[0, -1] = 0

        def encode(**args):
            return model.encoder(
                **args,
                attention_mask=T.ones_like(ids),
                return_dict=True,
                use_cache=False,
            ).last_hidden_state

        def context():
            return encode(input_ids=ids, whole_word_ids=w)

        before = context().detach()
        T.testing.assert_close(
            before, encode(inputs_embeds=model.shared(ids) + word(w))
        )
        labels = tok(str(h[-1]), return_tensors="pt").input_ids
        result = model(
            input_ids=ids,
            whole_word_ids=w,
            labels=labels,
            reduce_loss=True,
            use_cache=False,
        )
        T.testing.assert_close(
            result.loss,
            -result.logits.log_softmax(-1).gather(-1, labels[:, :, None]).mean(),
        )
        step(word, result.loss)
        assert not T.equal(context(), before)
        decode(
            model,
            context().detach(),
            {i: tuple(tok.encode(str(i), add_special_tokens=False)) for i in catalog},
        )
        record(
            "R08",
            p,
            "P5",
            "AUTHOR_ENCODER_CE_PREFIX",
            arrhash(d),
            candidates=len(catalog),
        )
        del model, result, word
        tiger(p, d, h, hist)


def tiger(p, d, h, hist):
    ids = sorted(set(sum(list(hist.values()), [])))
    x = T.tensor(d["text"][ids], dtype=T.float32)
    assert x.abs().sum() > 0
    enc = nn.Sequential(nn.Linear(x.size(1), 32), nn.ReLU(), nn.Linear(32, 16))
    dec = nn.Linear(16, x.size(1))
    books = nn.ParameterList([nn.Parameter(T.randn(8, 16) * 0.05) for _ in range(3)])

    def quantize():
        z = enc(x)
        r = z
        codes = []
        loss = 0
        for book in books:
            idx = ((r[:, None] - book) ** 2).sum(-1).argmin(1)
            assert idx.tolist() == [
                min(
                    range(len(book)),
                    key=lambda i: float((v - book[i].detach().double()).norm()),
                )
                for v in r.detach().double()
            ]
            c = book[idx]
            loss = loss + F.mse_loss(r.detach(), c) + 0.25 * F.mse_loss(r, c.detach())
            r = r - c.detach()
            codes.append(idx)
        return loss + F.mse_loss(dec(z - r.detach()), x), codebook(
            T.stack(codes, 1).tolist(), ids
        )

    step(nn.ModuleList([enc, dec, books]), quantize()[0])
    assert all(b.grad.abs().sum() > 0 for b in books)
    codes = quantize()[1]
    lookup = {
        i: tuple(2 + 8 * j + n for j, n in enumerate(c)) for i, c in codes.items()
    }
    net = T5ForConditionalGeneration(
        T5Config(
            vocab_size=26 + len(ids),
            d_model=32,
            d_kv=8,
            num_heads=4,
            num_layers=1,
            d_ff=64,
            pad_token_id=0,
            eos_token_id=1,
            decoder_start_token_id=0,
            dropout_rate=0.0,
        )
    )
    seq = T.tensor([[v for i in h[:-1] for v in lookup[i]] + [1]])
    step(net, net(input_ids=seq, labels=T.tensor([lookup[h[-1]] + (1,)])).loss)
    decode(net, net.encoder(input_ids=seq).last_hidden_state, lookup)
    record(
        "R08", p, "TIGER", "RQ_VAE_NN_SUFFIX_T5_PREFIX", arrhash(d), candidates=len(ids)
    )


def dialogue_checks():
    from target_core import dialogue
    from torch_geometric.nn import GCNConv
    from prepare52 import graph_table

    T.manual_seed(47)
    rd = Path("data/verified52/RD")
    d = get("RD", "KGSF")
    pins = json.load(open("MAG_REAL/scripts/sources52.json"))["RD"]

    def table(n):
        path = assets / "rr4" / n
        need(sha(path) == pins[n]["sha"], "REDIAL_GRAPH")
        return graph_table(path)

    ids = table("entity2entityId.pkl")
    movie = {str(m): ids[u] for m, u in table("id2entity.pkl").items() if u in ids}
    edges = table("subkg.pkl")
    z = zipfile.ZipFile("data/mag_verified_cache/RD.zip")
    if "website-data/redial_dataset.zip" in z.namelist():
        z = zipfile.ZipFile(io.BytesIO(z.read("website-data/redial_dataset.zip")))
    seeds = []
    targets = []
    words = []
    for line in z.open("train_data.jsonl"):
        row = json.loads(line)
        result = dialogue(row)
        if not result:
            continue
        seen, offered, cut = result
        if len(seen) < 2 or not all(i in movie for i in seen + offered):
            continue
        text = []
        for msg in row["messages"]:
            if msg["messageId"] == cut:
                break
            text.extend(re.findall("[a-z]+", msg["text"].lower()))
        words.append(text)
        seeds.append([movie[i] for i in seen])
        targets.append(movie[offered[0]])
        if len(seeds) == 8:
            break
    assert len(seeds) == 8
    heads = sorted(set(sum(seeds, []) + targets + list(movie.values())[:1900]))
    nodes = sorted(set(heads) | {t for h in heads for r, t in edges.get(h, [])})
    index = {n: i for i, n in enumerate(nodes)}
    kg = {
        index[h]: [(r + 1, index[t]) for r, t in edges.get(h, []) if h != t]
        for h in heads
    }
    kg[index[heads[0]]].append((999999, index[heads[0]]))
    seeds = [[index[i] for i in s] for s in seeds]
    y = T.tensor([index[i] for i in targets])
    code = (
        source("KBRD", "parlai/agents/kbrd/modules.py")
        .replace(".cuda()", "")
        .replace("F.softmax(e)", "F.softmax(e, dim=0)")
        .replace("import networkx as nx", "")
        .replace("from sklearn.metrics import roc_auc_score", "")
    )
    net = mod("author_kbrd", code).KBRD(len(nodes), 1, 8, kg, None, None, 2)
    assert net.n_relation > 1
    res = net(seeds, y)
    u, v = net.user_representation(seeds)
    a = net.self_attn
    ref = T.stack(
        [
            sum(
                w * r
                for w, r in zip(
                    T.stack([(r @ a.a).tanh() @ a.b for r in v[s]])
                    .flatten()
                    .softmax(0),
                    v[s],
                )
            )
            for s in seeds
        ]
    )
    T.testing.assert_close(res["scores"], ref @ v.T + net.output.bias)
    T.testing.assert_close(res["scores"], net(seeds, y.roll(1))["scores"])
    step(net, res["loss"])
    assert net.rgcn.weight.grad.abs().sum() > 0
    record(
        "R19",
        "RD",
        "KBRD",
        "AUTHOR_RGCN_ATTENTION_CE",
        arrhash(d),
        nodes=len(nodes),
        dialogs=len(seeds),
    )
    z = zipfile.ZipFile(assets / "kg4.zip")
    src = z.read(next(n for n in z.namelist() if n.endswith("/models/graph.py")))
    need(
        hashlib.sha256(src).hexdigest()
        == "43f2989e298d93d06e9ca885c01a6550147f36f199f393d0189fe536f096c934",
        "ATTENTION",
    )
    cls = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.ClassDef) and n.name == "SelfAttentionLayer_batch"
    )
    code = ast.get_source_segment(src.decode(), cls).replace(
        "mask=1e-30*mask.float()",
        "mask=torch.zeros_like(mask,dtype=h.dtype).masked_fill(mask.bool(),-torch.inf)",
    )
    att = mod(
        "kg_attention", "import torch,torch.nn as nn,torch.nn.functional as F\n" + code
    ).SelfAttentionLayer_batch(8, 8)
    vocab = set(sum(words, []))
    pairs = [
        (a, b)
        for a, b in (
            s.split("\t") for s in (rd / "word_edges.tsv").read_text().splitlines()
        )
        if a in vocab and b in vocab
    ]
    ix = {w: i for i, w in enumerate(sorted(set(sum(map(list, pairs), []))))}
    gcn = GCNConv(8, 8)
    emb = nn.Embedding(len(ix), 8)
    feat = gcn(emb.weight, T.tensor([[ix[a], ix[b]] for a, b in pairs]).T)
    inputs = [feat[[ix[w] for w in sent if w in ix]] for sent in words]
    assert min(map(len, inputs)) > 0
    padded = nn.utils.rnn.pad_sequence(inputs, batch_first=True)
    mask = (
        T.arange(padded.size(1))[None, :] >= T.tensor(list(map(len, inputs)))[:, None]
    )
    assert mask.any()
    con, weights = att(padded.masked_fill(mask[:, :, None], 10), mask)
    assert weights[mask].abs().sum() == 0
    T.testing.assert_close(
        con,
        T.stack(
            [((v @ att.a).tanh() @ att.b).flatten().softmax(0) @ v for v in inputs]
        ),
    )
    u, v = net.user_representation(seeds)
    gate = nn.Sequential(nn.Linear(16, 8), nn.Linear(8, 1), nn.Sigmoid())
    w = gate(T.cat([con, u], 1))
    scores = F.linear(w * u + (1 - w) * con, v, net.output.bias)
    T.testing.assert_close(
        scores,
        w * (u @ v.T) + (1 - w) * (con @ v.T) + net.output.bias,
        atol=1e-5,
        rtol=1e-5,
    )
    step(nn.ModuleList([net, gate, gcn, emb, att]), F.cross_entropy(scores, y))
    assert all(
        p.grad.abs().sum() > 0
        for p in (gate[0].weight, att.a, gcn.lin.weight, net.rgcn.weight)
    )
    record(
        "R19",
        "RD",
        "KGSF",
        "MASKED_ATTENTION_GCN_GATE",
        arrhash(d),
        edges=len(pairs),
        dialogs=len(seeds),
    )


def policies():
    from ks_checks import compare, policy

    path = assets / "issue5.zip"
    need(
        sha(path) == "cd61ef1bff58291e1e97cc3addb2f73c2f1be3f473291af3bf3eb98aaaf4d2b9",
        "WINDOWS_ARCHIVE",
    )
    values = json.loads(zipfile.ZipFile(path).read("cells.json"))
    for name in ["UniformPolicy", "MyopicPolicy"]:
        (row,) = [
            r
            for r in values
            if (r["task"], r["profile"], r["method"]) == ("X08", "KS", name)
        ]
        assert (
            row["status"] == "OK"
            and row["dimensions"] == [32, 64]
            and row["source_check"]["KS.gz"] == "SHA256"
        )
        n, k = row["dimensions"]
        for shift in range(k):
            q = np.zeros((n, k))
            win = (np.arange(n) + shift) % k
            q[np.arange(n), win] = 1
            test = dict(
                action=np.zeros_like(q), immediate=q, nextstate=q, reward=np.zeros(n)
            )
            compare(test)
            if name == "UniformPolicy":
                assert (
                    hashlib.sha256(policy(name, q).astype("<f8").tobytes()).hexdigest()
                    == row["scores"]
                )
            else:
                assert np.array_equal(policy(name, q).argmax(1), win)
        q.fill(0.5)
        compare(test)
        q[:, 1] = np.nextafter(0.5, 1.0)
        compare(test)
        assert np.all(policy("MyopicPolicy", q)[:, 1] == 1)
        record(
            "X08",
            "KS",
            name,
            "WINDOWS_SCORE_HASH_AND_FORMULA"
            if name == "UniformPolicy"
            else "PROPERTY_ONLY_NO_RAW_REPLAY",
            row["input"],
            windows_run=row["run"],
            raw_replay=False,
            controls=(k + 2) * n,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("ASSERTIONS_REQUIRED")
    policies()
    dialogue_checks()
    amazon()
    assert len(rows) == 10
    Path(sys.argv[2]).write_text(json.dumps(rows, indent=2) + "\n")
