"""Unit checks for branches blocked on real files. Synthetic data is NEVER real profile evidence."""
import json,sys,hashlib,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from probe import cell, check
def fixture():
    rng=np.random.default_rng(42);n,m=12,24
    ones=lambda a,b:rng.integers(0,2,(a,b)).astype(float)
    f=rng.normal
    x=ones(n,m)
    return dict(mask=x,R=x*rng.integers(1,6,(n,m)),seq=rng.integers(m,size=(n,8)),response=ones(n,m),
        trust=ones(n,n),kg=np.array([[i%24,i%4,i%13] for i in range(100)]),
        word_graph=ones(9,9),word_context=ones(n,9),images=f(size=(m,14)),language=f(size=(m,15)),
        title=rng.integers(50,size=(m,7)),abstract=rng.integers(50,size=(m,8)),topic=rng.integers(3,size=m),
        clicks=ones(n,m),fields=rng.integers(9,size=(n,m,5)),history_clicks=rng.integers(6,size=m),
        impressions=rng.integers(8,30,size=m),state=f(size=(n,5)),nextstate=f(size=(n,5)),
        action=np.eye(m)[rng.integers(m,size=n)],immediate=f(size=(n,m)),reward=f(size=n),simulator='FIXTURE',
        text=ones(m,9),V=ones(m,12),prop=np.full((n,m),.5),orders=(rng.random((n,12,m))<.09).astype(float))
def for_task(task, original):
    """Build only artificial test inputs. Do not repair invalid real records here."""
    if task in ('R10','R11'):
        orders = original['orders'].copy()
        n, width, count = orders.shape
        # The adapters expect contiguous, nonempty baskets, with a visible suffix in R11.
        for user in range(n):
            for j in range(width):
                item = (3*user + j) % count
                orders[user, j, item] = 1
                orders[user, j, (item+1) % count] = 1
        return dict(original, orders=orders)
    if task == 'R19':
        n, count = original['mask'].shape
        users = np.arange(n)
        seq = np.column_stack((users % 4, 4+users % 4, 8+users % 4, 12+users % 4))
        clock = np.broadcast_to(np.arange(4, dtype=float), seq.shape).copy()
        mask = np.zeros((n,count))
        mask[users[:,None],seq] = 1
        response = np.zeros_like(mask)
        response[users,seq[:,2]] = 1
        # This synthetic dictionary describes items, never the hidden answer.
        dictionary = np.eye(len(original['word_graph']))[np.arange(count)%len(original['word_graph'])]
        return dict(mask=mask, seq=seq, clock=clock, freq=mask.copy(), response=response,
                    kg=original['kg'], word_graph=original['word_graph'], item_words=dictionary)
    return original


if __name__=='__main__':
    failures=0
    data=fixture();scope=json.loads((Path(__file__).resolve().parents[1]/'scope.json').read_text())
    more={'R10','R11','R15','R19','R20','R22','X02','X05','X06','X08'}
    done=set()
    with Path(sys.argv[1]).open('x') as out:
        for row in scope['cells']:
            t,m=row['task'],row['method']
            if t not in more or (t,m) in done:continue
            done.add((t,m))
            r=dict(method=m,task=t,input='ARTIFICIAL',status='UNIT_ONLY')
            try:r.update(cell('FIXTURE',t,m,for_task(t,data)))
            except Exception as e:
                failures+=1
                r.update(status='UNIT_FAILED',error=type(e).__name__+' '+str(e)[:165]);traceback.print_exc(limit=2)
            print('UNIT',t,m,r['status'],r.get('error',''),flush=True)
            out.write(json.dumps(r,ensure_ascii=False)+'\n');out.flush()

    if failures:sys.exit(2)
