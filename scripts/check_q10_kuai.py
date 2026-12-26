from q10_inputs import out, root, cache, need
from kuai_control import build, torch
from online_ddpg import Online
import tempfile
from pathlib import Path

torch.set_num_threads(1)
import sys, urllib.request, hashlib
from boot import read, sha

folder = out / "KS"
folder.mkdir(parents=True, exist_ok=True)
for name, meta in read(root / "MAG_REAL/scripts/sources52.json")["KS"].items():
    f = folder / name
    if not f.exists():
        local = root / "data/verified52/KS" / name
        if local.is_file():
            b = local.read_bytes()
        else:
            need("--fetch" in sys.argv, "KS_SOURCE_REQUIRED")
            with urllib.request.urlopen(meta["url"], timeout=30) as resp:
                b = resp.read(meta["size"] + 1)
        need(
            len(b) == meta["size"] and hashlib.sha256(b).hexdigest() == meta["sha"],
            "KS_CONTROL_HASH",
        )
        with f.open("xb") as file:
            file.write(b)
    need(sha(f) == meta["sha"], "KS_CONTROL_SOURCE")
raw = cache / "KS.gz"
Env = build(
    raw if raw.exists() else root / "data/full/KS.gz", out / "KS", 52, 256, 32, 8
)
n = len(Env().reset())


def launch():
    return Online(Env(), n, 32, 48, 8, 7, sigma=0.12, theta=0.15, gamma=0.95, tau=0.01)


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "ctrl.pt"
    a, b, c = launch(), launch(), launch()
    a.run(96, lambda: False, path, 32)
    try:
        b.run(96, lambda: b.steps == 45, path, 32)
    except InterruptedError:
        pass
    c.restore(path)
    need(c.steps == 45, "STOP")
    c.run(96, lambda: False, path, 32)
    need(
        c.episodes == a.episodes == 12
        and all(torch.equal(x, y) for x, y in zip(c.buffer, a.buffer)),
        "BUFFER",
    )
    for k in ("actor", "critic", "ta", "tc"):
        need(
            all(
                torch.equal(x, y)
                for x, y in zip(c.objects[k].parameters(), a.objects[k].parameters())
            ),
            "STATE",
        )
    print(
        "DDPG KS CONTROL_ONLY response",
        Env.signature,
        "steps 96 episodes 12 resume 45 exact",
    )
import json

(out / "ddpg.json").write_text(
    json.dumps(
        [
            dict(
                method="DDPG",
                profile="KS",
                scope="RESPONSE_CONTROL",
                steps=96,
                stop=45,
                episodes=12,
                response=Env.signature,
            )
        ],
        indent=2,
    )
)
