"""Functional controls only. Use a logical clock, never measure student performance."""

from study_inventory import CODE, digest
from query_contracts import redial, timed_catalog
from itertools import count
from x08_response import scenarios

assert (CODE / "query_contracts.py").exists()


def reject(code, fn):
    try:
        fn()
    except RuntimeError as err:
        assert code in str(err)
    else:
        raise AssertionError(code)


def msg(i, who, text):
    return dict(messageId=i, senderWorkerId=who, text=text)


row = dict(
    respondentWorkerId=2,
    initiatorWorkerId=1,
    movieMentions={"1": "A", "2": "A", "3": "B"},
    messages=[msg(0, 1, "@1"), msg(1, 2, "@1"), msg(2, 2, "@3 @2 @2"), msg(3, 1, "later @4")],
    respondentQuestions={"3": {"suggested": 1}},
    initiatorQuestions={"2": {"liked": 1}},
)
ids = {"1": 100, "2": 200, "3": 300}
res = redial(row, ids)
assert res["held"] == dict(cut=2, first_new=[200, 300], annotated_suggestion=[300], explicit_like=[200])
assert res["inputs"] == redial(dict(row, messages=row["messages"][:3], initiatorQuestions={}), ids)["inputs"]
assert redial(row, dict(ids, **{"2": 300}))["excluded"] == "ambiguous"
assert redial(row, {})["excluded"] == "unmapped"
print("PASS first new titles, repeated, ambiguous and unknown IDs; likes separate")
q = [[1, [3, 4]], [2, [1]]]
calls = []


def rank(query):
    calls.append(query[0])
    return [5, 6]


_, audit = timed_catalog(q, digest(q), rank, lambda: False, clock=count(step=3).__next__)
assert calls == [1, 2] * 55 and audit["n"] == 10 and audit["p95_ns"] == 3
reject("QUERY_SET", lambda: timed_catalog(q[::-1], digest(q), rank, lambda: False))
reject("RANK", lambda: timed_catalog(q, digest(q), lambda q: [3], lambda: False))
print("PASS R23 logical clock, identical queries, seen rejection")
a = list(range(1000))
b = list(range(1000, 2000))
scenarios([3000], a, b)
reject("COUNT", lambda: scenarios([3000], a, b[:-1]))
reject("OVERLAP", lambda: scenarios([1000], a, b))
print("PASS X08 disjoint training/selection/final seeds, 1000 starts each evaluation")
