"""Technical comparisons only. Run before and after edits, passing the first log as argv[1]."""
import json
import sys
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import inputs, scoring, verify


def audit():
    scope = json.loads(Path('scope.json').read_text())
    methods = {m for g in 'F07 F08 F09 F10 F13'.split() for m in scope['groups'][g]['methods']}
    previous = {}
    if len(sys.argv) > 1:
        for line in Path(sys.argv[1]).read_text().splitlines():
            if line.startswith('CELL '):
                r = json.loads(line[5:])
                if r['key'] in previous: raise ValueError('duplicate cell')
                previous[r['key']] = r
        if not previous: raise ValueError('empty audit file')
        from learn03 import track_updates
    counts = defaultdict(Counter)
    groups = defaultdict(list)
    for c in scope['cells']:
        m,t,p = c['method'],c['task'],c['dataset']
        if m not in methods:
            continue
        key = '/'.join((m,t,p))
        with np.load('samples/'+p+'.npz',allow_pickle=False) as pack:
            d,x,pool,active = inputs(p,t,dict(pack))
        trace = []
        if previous:
            with track_updates(trace):
                s = scoring(m,d,x,t)
            if m not in ('CF+CBF','SwitchHybrid'):
                if len(trace) != 2 or not all(v > 0 and np.isfinite(v) for _,v in trace): raise ValueError(key)
                counts[m]['trained'] += 1
            elif trace: raise ValueError('unexpected updates '+key)
        else:
            s = scoring(m,d,x,t)
        z = verify(s,x,pool,active,t,m,d)
        pop = scoring('MostPopular',d,x,t)
        popular = verify(pop,x,pool,active,t,m,d)
        eligible = pool[active & (pool.sum(1)>=5)]
        scores = s[active & (pool.sum(1)>=5)]
        flat = sum(np.ptp(row[mask]) < 1e-10 for row,mask in zip(scores,eligible))
        record = dict(key=key,s=z['scores'],top=z['output'],flat=int(flat),
                      pop_top=z['output']==popular['output'],updates=trace)
        print('CELL',json.dumps(record))
        groups[t,p].append(record)
        counts[m].update(cells=1,flat=int(flat),pop_top=int(record['pop_top']))
        if previous:
            old = previous[key]
            counts[m].update(scores_changed=int(record['s']!=old['s']),
                             top_changed=int(record['top']!=old['top']))
            if flat>old['flat'] or (record['pop_top'] and not old['pop_top']):
                print('REGRESSION',key)
    if previous:
        if len(previous)!=sum(v['cells'] for v in counts.values()): raise ValueError('incomplete')
        if any(v['scores_changed'] or v['top_changed'] for v in counts.values()): raise ValueError('changed results')
    for m,c in counts.items():
        print('SUMMARY',m,dict(c))
    for group,records in groups.items():
        for a,b in combinations(records,2):
            for field in ('s','top'):
                if a[field]==b[field]:
                    print('MATCH',field,a['key'],b['key'])


if __name__ == '__main__':
    audit()
