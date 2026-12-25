"""Aggregate diagnostics only. Reproduce flat candidate scores without printing data.

Run from the copy root with python3 -I scripts/audit_prefixes.py. This is
separate from the fixed checker. No artificial inputs, training series or metrics.
"""
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import inputs, verify
from core import scoring

TASKS = set('R05 R06 R07 R08 R09 R10 R11 R12 R19 R21'.split())


def audit():
    scope = json.loads(Path('scope.json').read_text())
    with Path('logs/candidate_01.jsonl').open() as stream:
        old = {(r['profile'],r['task'],r['method']): r for r in map(json.loads,stream)}
    totals = Counter()
    for profile in scope['dataset_profiles']:
        rows = [r for r in scope['cells'] if r['dataset']==profile and r['task'] in TASKS]
        if not rows:
            continue
        path = Path('samples') / (profile+'.npz')
        if not path.is_file():
            totals['missing'] += len(rows)
            print(profile,'missing',len(rows))
            continue
        with np.load(path,allow_pickle=False) as pack:
            data = dict(pack)
        for row in rows:
            task, method = row['task'],row['method']
            prev = old[profile,task,method]
            if method in ('KBRD','KGSF') and 'kg' not in data:
                totals['missing_graph'] += 1
                continue
            d,x,pool,active = inputs(profile,task,data)
            scores = scoring(method,d,x,task)
            rec = verify(scores,x,pool,active,task,method,d)
            totals['checked'] += 1
            if prev['scores'] != rec['scores']:
                totals['changed_scores'] += 1
            if prev['queries'] != rec['queries']:
                print(profile,task,method,'queries before/after',prev['queries'],rec['queries'])
            requests = np.flatnonzero(active & (pool.sum(1)>=5))[:8]
            flat = sum(np.ptp(scores[u,pool[u]]) < 1e-10 for u in requests)
            if flat:
                print(profile,task,method,'flat',flat,'of',len(requests))
            if task in ('R07','R09','R12') and method=='Markov-1':
                # Check that a flat zero is explained by missing outgoing
                # edges from all items in the final visible group.
                sources = set()
                for u in np.flatnonzero(d.get('train_rows',np.ones(len(x),bool))):
                    valid = (d['seq'][u]>=0) & (d['clock'][u]<d['clock'][u,-1])
                    sources.update(d['seq'][u,valid])
                for u in requests:
                    end = (d['seq'][u]>=0) & (d['clock'][u]==d['clock'][u,-1])
                    missing = sources.isdisjoint(d['seq'][u,end])
                    if missing != (not scores[u].any()):
                        raise AssertionError('unexplained transition result')
    print(dict(totals))


if __name__ == '__main__':
    audit()
