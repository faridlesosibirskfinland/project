"""Small synthetic reference workload. No project data or model downloads."""
import math
import random
import time

METHODS = ("MostPopular", "Random", "GenreCos", "UserKNN", "ItemKNN", "Hybrid")
SCENARIOS = ("Однородные интересы", "Смешанные интересы", "Длинный хвост")
N, M, H, T = 128, 480, 14, 6

def generate(seed, scenario):
    rng = random.Random(seed)
    histories, labels = [], []
    for _ in range(N):
        topic = rng.randrange(12)
        items = {}
        while len(items) < H + T:
            cat = topic if rng.random() < (.84, .40, .65)[scenario] else rng.randrange(12)
            pos = int(rng.random() ** (1.1, 1.3, 2.8)[scenario] * (M // 12))
            items[12 * pos + cat] = None
        values = list(items)
        histories.append(frozenset(values[:H]))
        labels.append(sorted(values[H:]))
    return histories, labels

def fit(name, history):
    if name == "Random":
        return None
    if name == "UserKNN":
        return history
    if name == "GenreCos":
        return [i % 12 for i in range(M)]
    counts = [0]*M
    for row in history:
        for i in row:
            counts[i] += 1
    if name == "MostPopular":
        return counts
    matrix = [[0.0]*M for _ in range(M)]
    for row in history:
        for a in row:
            for b in row:
                if a != b:
                    matrix[a][b] += 1.0
    for a in range(M):
        for b, x in enumerate(matrix[a]):
            if x:
                matrix[a][b] = x / math.sqrt(counts[a]*counts[b])
    return matrix

def recommend(name, model, history, u, seed, k):
    if name == "Random":
        rng = random.Random(seed*10000 + u)
        score = [rng.random() for _ in range(M)]
    elif name == "MostPopular":
        score = model
    elif name == "UserKNN":
        score = [0]*M
        neighbors = sorted(((len(history & row), v) for v,row in enumerate(model) if v != u),
                           key=lambda x: (-x[0],x[1]))[:24]
        for weight,v in neighbors:
            for i in model[v]:
                score[i] += weight
    else:
        def genre():
            f = [0]*12
            for i in history:
                f[i%12] += 1
            length = math.sqrt(sum(x*x for x in f))
            return [f[i%12]/length for i in range(M)]
        if name == "GenreCos":
            score = genre()
        else:
            score = [0.0]*M
            for i in sorted(history):
                for j,s in enumerate(model[i]):
                    score[j] += s
            if name == "Hybrid":
                prior = genre()
                bound = max((x for i,x in enumerate(score) if i not in history),default=1) or 1
                score = [.65*x/bound + .35*g for x,g in zip(score,prior)]
    # Candidates arrive by increasing ID. Python sort is stable.
    return sorted((i for i in range(M) if i not in history),key=score.__getitem__,reverse=True)[:k]

def metrics(top, truth):
    hits = [i for i,v in enumerate(top) if v in truth]
    ideal = sum(1 / math.log2(i+2) for i in range(min(len(top),len(truth))))
    return (sum(1 / math.log2(i+2) for i in hits)/ideal, len(hits)/len(truth), int(bool(hits)))

def trial(index, config):
    scenario = index % len(SCENARIOS)
    seed = config['seed'] + index
    k = config['k']
    t0 = time.perf_counter()
    histories, labels = generate(seed, scenario)
    base = time.perf_counter()-t0
    raw, summary = [], []
    offset = index % len(METHODS)
    for name in METHODS[offset:]+METHODS[:offset]:
        start = time.perf_counter()
        model = fit(name,histories)
        fit_ms = (time.perf_counter()-start)*1000
        for u in range(3):
            recommend(name,model,histories[u],u,seed,k)
        scores, lat = [], []
        for u, known in enumerate(histories):
            start = time.perf_counter_ns()
            top = recommend(name,model,known,u,seed,k)
            dt = time.perf_counter_ns()-start
            if len(set(top))!=k or known.intersection(top) or not all(0<=i<M for i in top):
                raise ValueError('invalid list')
            vals = metrics(top,labels[u])
            scores.append(vals)
            lat.append(dt)
            raw.append([name,u,labels[u],top,*vals,dt])
        del model
        means = [math.fsum(z)/N for z in zip(*scores)]
        summary.append(dict(method=name,ndcg=means[0],recall=means[1],hr=means[2],
                            fit_ms=fit_ms,p50_ms=sorted(lat)[math.ceil(.5*N)-1]/1e6,
                            p95_ms=sorted(lat)[math.ceil(.95*N)-1]/1e6,queries=N))
    return dict(scenario=scenario,seed=seed,prep_ms=1000*base,summary=summary,raw=raw)

RAW = ['method','profile','relevant_ids','top_ids','ndcg','recall','hit','latency_ns']
