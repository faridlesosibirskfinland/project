import sys, math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MAG_REAL/scripts"))
from study_metrics import ranking, rating, clicks, importance, paired

a = ranking([3, 1, 2], [5, 5, 4], {3, 2}, 2)
assert (
    a["recall"] == a["mrr"] == 0.5 and abs(a["ndcg"] - 1 / (1 + math.log2(3))) < 1e-12
)
assert a == ranking([2, 3, 1], [4, 5, 5], {3, 2}, 2)
assert ranking([1], [1], set(), 1) is None
assert rating([1, 4], [2, 3]) == dict(mae=1, mse=1, rmse=1)
assert clicks([1, 0], [0.5, 0.5]) == dict(auc=0.5, logloss=math.log(2))
assert clicks([0, 1, 0, 1], [0.1, 0.4, 0.35, 0.8])["auc"] == 1
assert clicks([1], [0.5])["auc"] is None
assert importance([1, 0], [0.5, 0.5], [1, 0]) == dict(ips=1, snips=1, ess=1)
assert paired({1: 2, 2: 3}, {2: 2, 1: 1}, 42, 500, 0.05)["interval"] == [1, 1]
for fn in [
    lambda: ranking([1, 1], [1, 0], {1}, 1),
    lambda: ranking([1], [1], {2}, 1),
    lambda: clicks([1], [1.2]),
    lambda: importance([1], [0], [1]),
    lambda: rating([1], [float("nan")]),
    lambda: paired({1: 2, 2: 3}, {1: 2, 3: 4}, 42, 500, 0.05),
]:
    try:
        fn()
    except ValueError:
        continue
    raise AssertionError("bad input accepted")
print(
    "PASS standalone ranking, ties, recall, hit, reciprocal rank, rating, AUC, log loss, IPS, pairing and invalid inputs"
)
