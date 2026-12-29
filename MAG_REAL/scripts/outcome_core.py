"""R01 worker for a separately isolated evaluator. Requires an externally sealed choice."""

import math
from pathlib import Path
from validation_core import predict_catalog, evaluate, need, digest
from study_metrics import paired
from r01_event_store import EventRows, streaming_digest


class R01Outcome:
    def __init__(self, root, training, read_truth, cut, end, k, grids, seeds, lock, *, max_bytes=None, task="R01"):
        self.task=task
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        need(
            cut < end
            and type(k) == int
            and k > 0
            and (training.validate_window(None, cut) if isinstance(training, EventRows)
                 else all(r[0] < cut for r in training)),
            "TRAIN",
        )
        self.past = training if isinstance(training, EventRows) else tuple(training)
        self.max_bytes = max_bytes
        self.read_truth = read_truth
        self.cut, self.end, self.k = cut, end, k
        self.grids, self.seeds, self.lock = grids, seeds, lock

    def evaluate(self, rid, key, config, freeze, stop):
        method = key[2]
        need(key[0] == self.task and freeze == digest(self.lock), "FREEZE")
        choices = [r for r in self.lock["choices"] if r["key"] == key]
        need(len(choices) == 1 and choices[0]["config"] == config, "SELECTION")
        params = self.grids[method][config]
        need(
            digest(params) == choices[0]["params_sha"] and "seed" not in params,
            "PARAMETERS",
        )
        seeds = self.seeds[method]
        need(seeds and len(set(seeds)) == len(seeds), "SEEDS")
        outputs = []
        for seed in seeds:
            if stop():
                raise InterruptedError
            name = digest([rid, key, freeze, seed])
            pred = predict_catalog(
                self.root / (name + ".sqlite"),
                self.past,
                self.cut,
                method,
                dict(params, seed=seed),
                self.k,
                stop,
                max_bytes=self.max_bytes, read_stop=stop,
            )
            outputs.append((seed, pred))
        if stop():
            raise InterruptedError
        source = self.read_truth()
        truth = source if isinstance(source, EventRows) else tuple(source)
        need(
            truth
            and (truth.validate_window(self.cut, self.end, stop=stop) if isinstance(truth, EventRows)
                 else all(self.cut <= t < self.end and y in (0, 1) for t, u, i, y in truth)),
            "TEST_WINDOW",
        )
        repeats = []
        for seed, pred in outputs:
            rows = []
            coverage = {}
            metrics = evaluate(pred, self.past, truth, self.k, stop, collect=rows, coverage=coverage,
                               max_bytes=self.max_bytes)
            repeats.append(
                dict(
                    seed=seed,
                    predictions=digest(pred),
                    metrics=metrics, coverage=coverage,
                    units=[[digest([rid, key[:2], u]), a, b] for u, a, b in rows],
                )
            )
        return dict(
            key=key,
            config=config,
            freeze=freeze,
            window=streaming_digest([self.past, truth, self.cut, self.end, self.k], stop=stop),
            repeats=repeats,
        )


def analyze(values, stop, *, baseline, contrasts, alpha, draws, seed):
    need(values and 0 < alpha < 1 and draws > 0, "DESIGN")
    base = values[0]
    coverage = base["repeats"][0].get("coverage") if base["repeats"] else None
    means = {}
    users = None
    for v in values:
        if stop():
            raise InterruptedError
        name = v["key"][2]
        need(
            v["key"][:2] == base["key"][:2]
            and v["freeze"] == base["freeze"]
            and v["window"] == base["window"]
            and name not in means,
            "BLOCK",
        )
        runs = v["repeats"]
        need(runs and len({r["seed"] for r in runs}) == len(runs), "REPEATS")
        data = []
        for r in runs:
            need(r.get("coverage") == coverage, "COVERAGE")
            d = {u: (a, b) for u, a, b in r["units"]}
            if users is None:
                users = set(d)
            need(
                set(d) == users
                and len(d) == len(r["units"])
                and len(d) > 1
                and all(0 <= a <= 1 and 0 <= b <= 1 for a, b in d.values()),
                "UNITS",
            )
            data.append(d)
        means[name] = {
            u: [math.fsum(r[u][j] for r in data) / len(data) for j in (0, 1)]
            for u in sorted(users)
        }

    def scores(m):
        return {u: v[0] for u, v in means[m].items()}

    estimates = {}
    for m in contrasts:
        if stop():
            raise InterruptedError
        need(
            m != baseline and m in means and baseline in means and m not in estimates,
            "CONTRAST",
        )
        estimates[m] = paired(scores(m), scores(baseline), seed, draws, alpha, stop=stop)
    return dict(
        block=base["key"][:2], coverage=coverage,
        users=len(users),
        baseline=baseline,
        alpha=alpha,
        draws=draws,
        seed=seed,
        vs_baseline=estimates,
        per_seed={v["key"][2]: [dict(seed=r["seed"], ndcg=math.fsum(t[1] for t in r["units"])/len(users),
                   recall=math.fsum(t[2] for t in r["units"])/len(users)) for r in v["repeats"]] for v in values},
        confirmatory=(base["key"][0]=="R01" and base["key"][1] in ("ML1","ML20","OR","AB","GO")
                      and baseline=="MostPopular" and set(contrasts)=={"ItemKNN","EASE","iALS"}
                      and draws==100000 and seed==17 and alpha==0.05/15),
        inference="paired user percentile interval conditional on selected configs and seeds; small samples limit precision",
        quality={
            m: dict(
                ndcg=math.fsum(x[0] for x in d.values()) / len(users),
                recall=math.fsum(x[1] for x in d.values()) / len(users),
            )
            for m, d in means.items()
        },
    )
