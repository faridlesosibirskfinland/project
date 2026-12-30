"""Invented data only. Do not access any student's files."""

from pathlib import Path
import sqlite3, tempfile
import verify_saved_rankings as audit
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"MAG_REAL/scripts"))
from study_metrics import paired


def reject(fn):
    try:
        fn()
    except RuntimeError:
        return
    raise AssertionError


pop = audit.population(
    [(0, "9", "10", 1), (0, "9", "01", 0), (0, "11", "1", 1), (0, "9", "10", 1)],
    [(1, "9", "1", 1), (1, "11", "10", 1), (1, "9", "01", 1), (1, "9", "1", 1), (1, "3", "1", 1)],
)
scores, units = audit.measure(pop, [[2, 0], [1]])
assert scores == {"nDCG@10": 1.0, "Recall@10": 1.0} and len(units) == 2
reject(lambda: audit.measure(pop, [[2, 0], [0]]))
spec = dict(seed=17, draws=1000, alpha=0.05 / 15)
x = {"2": 0.1, "11": 0.2, "3": 0.4}
y = {"2": 0.6, "11": 0.1, "3": 0.3}
assert audit.paired([x, x], [y], spec) == paired(x, y, **spec)
with tempfile.TemporaryDirectory() as tmp:
    state = Path(tmp).resolve()
    db = sqlite3.connect(state / "thesis.sqlite3")
    db.executescript(
        "create table run(id,state); insert into run values(1,'DONE'); create table results(id,pos,payload);insert into results values(1,0,'{}');"
    )
    db.close()
    assert audit.ledger(state, 1, audit.digest([{}])) == [{}]
    reject(lambda: audit.ledger(state, 1, audit.digest([{"x": 1}])))
print(
    "PASS synthetic read-only ledger, tamper, decimal ordering, mask, repeated purchases, recall, discounted gain and paired bootstrap. No real predictions read."
)
