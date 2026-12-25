"""Small independent positive and negative examples. These rows never enter results/cells_538.csv."""
from pathlib import Path
import json,sys,hashlib,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from contracts import fixture
from core import scoring
from probe import cell,verify,check,inputs
def run():
    done=[]
    def case(name,ok):
        check(bool(ok),name)
        print('CONTROL_PASS',name);done.append(name)
    def reject(name,func):
        try:func()
        except (ValueError,KeyError):case(name,True);return
        raise AssertionError('unsafe acceptance '+name)
    d=fixture();x=d['mask'];b=x.shape[1];m=x.shape[0]
    def score(method):
        return scoring(method,d,x,'R01')
    counts=[sum(row[i] for row in x) for i in range(b)]
    case('independent_counts',np.array_equal(score('MostPopular')[0],counts))
    case('determinism',np.array_equal(score('Random'),score('Random')))
    case('mean_rating',np.isclose(score('GlobalMean')[0,0],sum(d['R'][x>0])/x.sum()))
    Y=score('EASE')
    expected=[]
    for j in range(b):
        others=np.delete(x,j,1)
        w=np.linalg.solve(others.T@others+15*np.eye(b-1),others.T@x[:,j])
        expected.append(others@w)
    case('EASE_ridge',np.allclose(Y,np.stack(expected,1)))
    case('SVD_truncation',np.linalg.matrix_rank(score('PureSVD'),tol=1e-8)<=6)
    case('KMeans_frequency',np.unique(score('KMeans-Pop')).size>2)
    case('KMeans_neighbor',np.unique(score('KMeans-UserKNN')).size>2)
    test,p,cand,active=inputs('EX','R06',d)
    case('hidden_catalog',np.all(p[:,:16]==0) and np.all(cand[:,16:]==False))
    _,p,cand,active=inputs('EX','R05',d)
    case('hidden_users',np.all(p[:4]==0) and np.all(active[4:]==False))
    _,p,cand,active=inputs('EX','R01',d)
    case('no_known_candidates',np.all(cand[x>0]==False))
    reject('nan',lambda:verify(x*np.nan,x,cand,active,'R01','m',d))
    reject('shape',lambda:verify(x.T,x,cand,active,'R01','m',d))
    reject('empty_catalog',lambda:verify(x,x,cand&False,active,'R01','m',d))
    reject('probability',lambda:verify(x*0,x,cand,active,'X07','m',d))
    reject('missing_simulator',lambda:cell('KS','X08','DDPG',{}))
    reject('missing_graph',lambda:cell('RD','R19','KBRD',{}))
    return done
if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2))
