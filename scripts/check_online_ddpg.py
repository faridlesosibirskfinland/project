from pathlib import Path
import tempfile, sys

sys.path.insert(0, str(Path("MAG_REAL/scripts").resolve()))
from online_ddpg import Online, T, need

T.set_num_threads(1)


class Fixture:
    signature = "unit-control-v1"

    def reset(self):
        self.t = 0
        return [1, 0]

    def step(self, a):
        need(abs(a.sum().item() - 1) < 1e-6 and min(a) >= 0, "SIMPLEX")
        self.t += 1
        return [a[1], a[0]], float(a[0]) - self.t / 10, self.t == 6, False

    def state_dict(self):
        return dict(t=getattr(self, "t", 0))

    def load_state_dict(self, x):
        self.t = x["t"]


def agent():
    return Online(
        Fixture(), 2, 3, 17, 5, 21, sigma=0.15, theta=0.2, gamma=0.95, tau=0.01
    )


with tempfile.TemporaryDirectory() as td:
    path = Path(td) / "resume.pt"
    a, b, c = agent(), agent(), agent()
    a.run(72, lambda: False, path, 20)
    try:
        b.run(72, lambda: b.steps == 31, path, 20)
    except InterruptedError:
        pass
    c.restore(path)
    need(c.steps == 31, "STOP")
    c.run(72, lambda: False, path, 20)
    need(
        a.episodes == c.episodes == 12
        and all(T.equal(x, y) for x, y in zip(a.buffer, c.buffer)),
        "BUFFER",
    )
    for k in ("actor", "critic", "ta", "tc"):
        need(
            all(
                T.equal(x, y)
                for x, y in zip(a.objects[k].parameters(), c.objects[k].parameters())
            ),
            "REPLAY",
        )
    print(
        "DDPG FIXTURE_ONLY 72 steps 12 episodes stop 31 replay exact. X08 not qualified."
    )
