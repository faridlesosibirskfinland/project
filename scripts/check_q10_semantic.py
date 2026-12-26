from q10_inputs import np, out, need
from semantic_control import T, control
from heldout import Interrupted
import json, tempfile
from pathlib import Path

T.set_num_threads(1)
d = np.load(out / "AB.npz")
a, s = control(d, None, lambda: False)
print("GREEDY", s)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "checkpoint"
    for tag in ["rq", "seq"]:
        try:
            control(d, path, lambda: Path(str(path) + tag).exists())
        except Interrupted:
            pass
        else:
            raise ValueError("STOP")
    b, r = control(d, path, lambda: False)
    need(np.array_equal(a, b) and r == s, "RESUME")
print("PASS RQ and decoder recovery; no quality evaluation")
(out / "semantic.json").write_text(json.dumps(s))
