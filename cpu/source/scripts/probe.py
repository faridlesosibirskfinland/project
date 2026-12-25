"""The fixed checker owns the candidate restriction and the result validation."""
import os,sys,json,time,traceback,hashlib,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from core import scoring
def check(ok,label):
    if not ok: raise ValueError(label)
def inputs(p,t,d):
    d=dict(d);x=d['mask'].copy();n,b=x.shape
    if t.startswith('R') and p in ('AB','AT','AS','AZ','CD','DC','ML1','ML20','ML100'):
        x*=d['R']>=4
    pool=np.ones_like(x,dtype=bool);active=np.ones(n,dtype=bool)
    if t in ('R01','R02','R03','R04','R14','R15','R16','R17','R18','R19','R21','R23'):
        pool=d['mask']==0
    if t=='R05':
        x[:4]=0;active[4:]=False
    if t=='R06':
        x[:,:16]=0;pool[:,16:]=False
    if t=='R11':
        order=d['orders'].copy()
        visible=order[:,-1].copy()
        for row in visible:row[np.flatnonzero(row)[::2]]=0
        order[:,-1]=0;d['orders']=order;d['visible']=visible
        active=visible.sum(1)>0;pool=visible==0;x=order.max(1)
    if t=='R13':
        pool=(d['cost'][None,:]<=d['budget'][:,None])&(d['cost'][None,:]>0)
    if t in ('R07','R08','R09','R12'):
        active=(d['seq'][:,-2]>=0)
    if t=='R19':
        # Reconstruct the dialogue prefix only for query rows, no answer in its input.
        answer=d['response'].copy()
        for j in range(min(n,8)):
            seq=d['seq'][j];order=seq[seq>=0]
            cut=next((k for k,i in enumerate(order) if k>0 and answer[j,i]>0),0)
            x[j]=0;x[j,order[:cut]]=1;answer[j]=0
        active=np.arange(n)<8;active&=x.sum(1)>0;pool=x==0;d['response']=answer
    check(x.sum()>0,'empty train domain')
    return d,x,pool,active
def verify(scores,x,pool,active,t,m,d):
    s=np.asarray(scores,dtype=float)
    check(np.isfinite(s).all(),'nonfinite predictions')
    if m in ('ContextFM','FM','NeuCMFi','IndNeuMF','MONeuMF') and t in ('X03','X04'):
        count=len(d['pairs'])
        check(s.shape in ((count,),(count,1),(count,5)),'rating shape')
        if m in ('IndNeuMF','MONeuMF'):check(s.shape[1]==5,'aspect shape')
        z=s[:8]
    else:
        check(s.shape==x.shape,'unexpected score matrix')
        if t in ('X07','X08'):
            check((s>=0).all() and np.allclose(s.sum(1),1,atol=1e-5),'invalid policy')
            z=s[:8]
        elif t.startswith('X'):
            if t=='X05':check(((s>=0)&(s<=1)).all(),'CTR range')
            z=s[d['mask']>0][:8]
        else:
            z=[]
            for j in np.flatnonzero(active & (pool.sum(1)>=5))[:8]:
                eligible=np.flatnonzero(pool[j])
                top=eligible[np.argsort(-s[j,eligible],kind='stable')[:5]]
                check(len(set(top))==5 and pool[j,top].all(),'invalid top')
                z.append(top)
            z=np.array(z)
    check(len(z)>0,'no valid request')
    return dict(queries=len(z),dimensions=list(s.shape),distinct=int(len(np.unique(s))),output=hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest(),scores=hashlib.sha256(np.ascontiguousarray(s).tobytes()).hexdigest())
def cell(p,t,m,data):
    if t=='X08' and 'simulator' not in data:raise KeyError('KuaiSim and weights')
    if m in ('KBRD','KGSF') and 'kg' not in data:raise KeyError('aligned dialogue entities and knowledge graph')
    d,x,pool,active=inputs(p,t,data)
    result=scoring(m,d,x,t)
    return verify(result,x,pool,active,t,m,d)
def main():
    profile,path,job,output=sys.argv[1:5]
    with np.load(path,allow_pickle=False) as pack:data=dict(pack)
    for t,m in json.loads(Path(job).read_text()):
        start=time.perf_counter()
        record=dict(task=t,profile=profile,method=m)
        try:
            record.update(cell(profile,t,m,data));record['status']='IO_OK'
        except (KeyError,ImportError,NotImplementedError) as e:
            record.update(status='BLOCKED',error=type(e).__name__+' '+str(e)[:165])
        except Exception as e:
            record.update(status='ERROR',error=type(e).__name__+' '+str(e)[:165])
            traceback.print_exc(limit=3)
        record['wall']=round(time.perf_counter()-start,5)
        with Path(output).open('a',encoding='utf-8') as out:
            out.write(json.dumps(record,ensure_ascii=False)+'\n');out.flush();os.fsync(out.fileno())
        print(profile,t,m,record['status'],record.get('error',''),flush=True)
if __name__=='__main__':main()
