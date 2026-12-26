"""Ordered scientific workflow. No defaults for evidence, adapters or protocols."""

from copy import deepcopy
from boot import need
from thesis import digest, encode


class StudyExecutor:
    def __init__(self, plan, inputs, adapters, evidence, protocol, signature, approved):
        self.plan = deepcopy(plan)
        self.plan_sha = digest(plan)
        self.full_inputs = inputs
        self.adapters = dict(adapters)
        self.evidence = deepcopy(evidence)
        self.protocol = protocol
        self.approved = approved is True
        self.signature = digest(
            [
                signature,
                self.plan_sha,
                [[list(k), v] for k, v in sorted(self.evidence.items())],
            ]
        )
        self.index = {tuple(job): i for i, job in enumerate(plan)}
        self.keys = [tuple(j[1:]) for j in plan if j[0] == "test"]
        need(len(self.index) == len(plan) == 1214 and len(self.keys) == 538, "PLAN")

    def verify(self, key):
        return (
            self.protocol.verify(
                key, deepcopy(self.evidence[key]), self.adapters[key[-1]]
            )
            is True
        )

    def validate(self, job, result):
        if (
            not isinstance(result, dict)
            or result.get("job") != job
            or set(result) != {"job", "value"}
        ):
            return False
        encode(result)
        if job[0] == "freeze":
            v = result["value"]
            return (
                isinstance(v, list)
                and len(v) == len(self.keys)
                and all(
                    isinstance(x, dict)
                    and set(x) == {"key", "sha256"}
                    and x["key"] == list(k)
                    and isinstance(x["sha256"], str)
                    and len(x["sha256"]) == 64
                    for k, x in zip(self.keys, v)
                )
            )
        return self.protocol.validate(tuple(job), deepcopy(result["value"])) is True

    def execute_interruptible(self, rid, job, previous, stop):
        need(self.index[tuple(job)] == len(previous), "ORDER")
        if stop():
            raise InterruptedError()

        def get(phase, *key):
            j = (phase, *key)
            record = previous[self.index[j]]
            need(tuple(record["job"]) == j, "DEPENDENCY")
            return deepcopy(record["value"])

        phase, *args = job
        k = tuple(args)
        block = k[:2]
        if phase == "split":
            value = self.protocol.split(rid, block, self.full_inputs, stop)
        elif phase == "validation":
            value = self.protocol.validation(
                rid, k, self.adapters[k[-1]], get("split", *block), stop
            )
        elif phase == "freeze":
            value = [
                dict(key=list(c), sha256=digest(get("validation", *c)))
                for c in self.keys
            ]
        elif phase == "test":
            selection = get("validation", *k)
            frozen = get("freeze")[self.keys.index(k)]
            need(
                frozen == dict(key=list(k), sha256=digest(selection)), "FREEZE_MISMATCH"
            )
            value = self.protocol.test(
                rid, k, self.adapters[k[-1]], get("split", *block), selection, stop
            )
        elif phase == "analysis":
            results = {c[-1]: get("test", *c) for c in self.keys if c[:2] == block}
            value = self.protocol.analysis(rid, block, results, stop)
        elif phase == "report":
            groups = {tuple(j[1:]): get(*j) for j in self.plan if j[0] == "analysis"}
            value = self.protocol.report(rid, groups, stop)
        else:
            raise ValueError("PHASE")
        return dict(job=list(job), value=value)
