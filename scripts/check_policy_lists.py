import os, sys, json, hashlib
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
sys.path[:0] = [str(Path(p).resolve()) for p in ("MAG_REAL/scripts", "checked/scripts")]
from playlist_core import fit, rows, score, np
from policy_core import DDPG, T
from ranking_core import top
from adapters import inspect_inputs, NAMES, kuai

T.set_num_threads(1)
src = Path(sys.argv[1]) / "data/verified52"
for p in ("KS", "MP"):
    inspect_inputs(src / p, NAMES[p])
d = kuai(src / "KS", Path("data/mag_verified_cache/KS.gz"))
u, a, r, v = [
    T.tensor(d[k], dtype=T.float32) for k in ("state", "action", "reward", "nextstate")
]
agent = DDPG(u.shape[1], a.shape[1], 73)
with T.no_grad():
    future = agent.tc(T.cat([v, agent.ta(v)], 1)).flatten()
before = [w.clone() for w in agent.ta.parameters()]
# Exercise both branches on real transition values. Markers are test inputs, not inferred terminals.
done = T.arange(len(u)) % 2 == 0
y = agent.step(u, a, r, v, done)
assert T.equal(y[done], r[done]) and T.allclose(
    y[~done], r[~done] + 0.99 * future[~done]
)
assert any(not T.equal(w, z) for w, z in zip(before, agent.actor.parameters()))
assert all(
    T.allclose(0.995 * w + 0.005 * p, q, atol=1.0e-7)
    for w, p, q in zip(before, agent.actor.parameters(), agent.ta.parameters())
)
out = [
    dict(
        task="X08",
        profile="KS",
        method="DDPG",
        check="BELLMAN_AND_TARGET_ONLY",
        actual_terminals=False,
    )
]
print("DDPG PASS terminal and nonterminal formula only")
f = src / "MP" / NAMES["MP"][0]
raw = json.loads(f.read_text())["playlists"]
assert len(set(pl["pid"] for pl in raw)) == len(raw) == 1000
sequences = [[z["track_uri"] for z in pl["tracks"]] for pl in raw]
vocab, x = fit(sequences[:800])
tests = [s for s in sequences[800:] if len(s) > 5]
q = rows([s[:5] for s in tests], vocab)
assert not (q != rows([(s[:5] + ["MASK"])[:5] for s in tests], vocab)).nnz
print("MP catalog", len(vocab), "queries", len(tests))
for name in ("MostPopular", "ItemKNN", "PlaylistKNN", "TrackCooccur"):
    good = 0
    for start in range(0, len(tests), 8):
        batch = q[start : start + 8]
        z = score(name, x, batch)
        assert np.isfinite(z).all()
        for j, line in enumerate(z):
            i = j + start
            ids = top(line, q[i].indices, 10)
            assert len(ids) == 10 and not set(ids) & set(q[i].indices)
            good += bool((set(tests[i][5:]) - set(tests[i][:5])) & vocab.keys())
            if name == "TrackCooccur":
                ref = np.asarray(x[:, ids].T @ (x @ q[i].T).toarray()).ravel()
                np.testing.assert_array_equal(line[ids], ref)
    print(name, good, len(tests), flush=True)
    out.append(
        dict(
            task="R22",
            profile="MP",
            method=name,
            check="PREFIX_ONLY",
            requests=len(tests),
            reachable=good,
            items=len(vocab),
        )
    )
Path(sys.argv[2]).write_text(json.dumps(out, indent=2) + "\n")
