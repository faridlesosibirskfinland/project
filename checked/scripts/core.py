"""Small CPU probes of named scoring rules on actual matrices. No test-set metrics."""
import numpy as np
from collections import Counter

def norm(a):
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-10)

def rows(a):
    return a/np.maximum(a.sum(1,keepdims=True),1e-10)

def sim(a):
    z=norm(a);s=z@z.T
    np.fill_diagonal(s,0)
    return s

def keep(s,k=12):
    x=s.copy();j=np.argsort(-x,axis=1,kind='stable')[:,k:]
    np.put_along_axis(x,j,0,axis=1)
    return x

def labels(x,k=5):
    centers=x[np.linspace(0,len(x)-1,k,dtype=int)].copy()
    for _ in range(6):
        lab=((x[:,None]-centers)**2).sum(2).argmin(1)
        for j in range(k):
            if (lab==j).any():centers[j]=x[lab==j].mean(0)
    return lab

def cluster_labels(x, k=5):
    """Bounded Lloyd iterations with deterministic, distinct initial points."""
    x = np.asarray(x, dtype=float)
    if not len(x) or k < 1:
        raise ValueError('empty clustering domain')
    seeds = x[np.linspace(0, len(x)-1, min(k, len(x)), dtype=int)]
    # Retain the original seed order for tie breaking. Fill duplicate slots
    # with the point farthest from its nearest retained center.
    first = np.unique(seeds, axis=0, return_index=True)[1]
    centers = seeds[np.sort(first)]
    while len(centers) < min(k, len(x)):
        distances = ((x[:, None] - centers)**2).sum(2).min(1)
        farthest = distances.argmax()
        if distances[farthest] == 0:
            break
        centers = np.vstack((centers, x[farthest]))

    def assign():
        return ((x[:, None] - centers)**2).sum(2).argmin(1)

    lab = assign()
    for _ in range(6):
        for j in range(len(centers)):
            members = x[lab == j]
            if len(members):
                centers[j] = members.mean(0)
        updated = assign()
        if np.array_equal(updated, lab):
            break
        lab = updated
    return lab


def cluster_scores(x, method):
    """Exclude the query itself from counts and cosine neighborhoods."""
    x = np.asarray(x, dtype=float)
    groups = cluster_labels(x)
    scores = np.empty_like(x)
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        local = x[idx]
        if method == 'KMeans-Pop':
            scores[idx] = local.sum(0) - local
        else:
            scores[idx] = keep(sim(local)) @ local
    return scores


def implicit(x):
    a,b=x.shape
    rng=np.random.default_rng(72)
    y=rng.normal(size=(b,6))*.1
    def solve(x,Y):
        regular=Y.T@Y+.12*np.eye(6)
        return np.array([np.linalg.solve(regular+12*(Y.T*r)@Y,13*(r@Y)) for r in x])
    for _ in range(3):u=solve(x,y);y=solve(x.T,u)
    return u@y.T

def bpr(x,rng):
    a,b=x.shape
    u=rng.normal(0,.1,(a,8));v=rng.normal(0,.1,(b,8))
    negatives=[np.flatnonzero(r==0) for r in x]
    changes=0
    for _ in range(2):
        for i,j in rng.permutation(np.argwhere(x))[:1200]:
            if len(negatives[i])==0:continue
            k=rng.choice(negatives[i]);p=u[i].copy();w=v[j]-v[k]
            g=1/(1+np.exp(np.clip(p@w,-30,30)))
            u[i]+=.04*(g*w-.01*p);v[j]+=.04*(g*p-.01*v[j]);v[k]-=.04*(g*p+.01*v[k])
            changes+=1
    if not changes:raise ValueError('no BPR triples')
    return u@v.T

def explicit(m,d,x,rng):
    a,b=x.shape
    r=d['R']*x
    mu=r.sum()/x.sum()
    avg=lambda y,k:y.sum(k)/np.maximum(x.sum(k),1)
    if m=='GlobalMean':return np.full_like(x,mu)
    bu=(r-mu*x).sum(1)/(5+x.sum(1));bi=(r-(mu+bu[:,None])*x).sum(0)/(5+x.sum(0))
    if m=='Bias':return mu+bu[:,None]+bi
    if m in ('UserKNN-Means','ItemKNN-Means'):
        def neighbor(z,mask):
            means=z.sum(1)/np.maximum(1,mask.sum(1))
            delta=z-mask*means[:,None]
            w=keep(np.maximum(0,sim(delta)))
            return means[:,None]+w@delta/np.maximum(w@mask,1e-9)
        return neighbor(r,x) if m.startswith('User') else neighbor(r.T,x.T).T
    if m=='SlopeOne':
        over=x.T@x;delta=r.T@x;np.fill_diagonal(over,0)
        weights=x@over.T
        return np.where(weights>0,(r@over.T+x@(delta-delta.T).T)/np.maximum(weights,1),mu)
    if m=='CoClustering':
        u=labels(r);i=labels(r.T);uc=np.eye(5)[u];ic=np.eye(5)[i]
        cell=(uc.T@r@ic+mu)/(uc.T@x@ic+1)
        ur=(uc.T@r.sum(1)+mu)/(uc.T@x.sum(1)+1)
        ir=(ic.T@r.sum(0)+mu)/(ic.T@x.sum(0)+1)
        return (avg(r,1)-ur[u])[:,None]+(avg(r,0)-ir[i])[None,:]+uc@cell@ic.T
    if m=='NMF':
        u=rng.random((a,6));v=rng.random((6,b))
        for _ in range(5):
            u*=r@v.T/((x*(u@v))@v.T+1e-8)
            v*=u.T@r/(u.T@(x*(u@v))+1e-8)
        return u@v
    if m=='BPMF':
        # Gibbs sampling with fixed Gaussian hyperpriors (engineering variant).
        y=rng.normal(0,.3,(b,5))
        def draw(x,r,V):
            ret=[]
            for row,obs in zip(x,r):
                cov=np.linalg.inv((V.T*row)@V+np.eye(5))
                ret.append(rng.multivariate_normal(cov@V.T@(obs-mu*row),cov))
            return np.array(ret)
        history=[]
        for _ in range(4):
            u=draw(x,r,y);y=draw(x.T,r.T,u);history.append(u@y.T+mu)
        return np.mean(history[1:],axis=0)
    if m not in ('BiasedMF','SVD++','MF-Naive','IPS-MF'):raise NotImplementedError(m)
    U=rng.normal(0,.1,(a,6));V=rng.normal(0,.1,(b,6));Y=rng.normal(0,.1,(b,6))
    aux=x/np.sqrt(np.maximum(1,x.sum(1,keepdims=True))) if m=='SVD++' else x*0
    biased=m in ('BiasedMF','SVD++')
    if not biased:mu=0;bu*=0;bi*=0
    for _ in range(6):
        user=U+aux@Y
        pred=mu+bu[:,None]+bi+user@V.T
        e=(r-pred)*x
        if m=='IPS-MF':e/=d['prop']
        e/=max(1,np.max(np.abs(e).sum(0)),np.max(np.abs(e).sum(1)))
        delta=e@V
        U+=.1*(delta-.01*U);V+=.1*(e.T@user-.01*V);Y+=.1*(aux.T@delta-.01*Y)
        if biased:bu+=.1*e.sum(1);bi+=.1*e.sum(0)
    return mu+bu[:,None]+bi+(U+aux@Y)@V.T

def original(x):
    return x@keep(sim(x.T))

def rerank(m,d,x):
    z=original(x);pop=x.sum(0);g=norm(d['V']);s=g@g.T
    tail=(pop<=np.median(pop)).astype(int)
    out=np.full(x.shape,-1.)
    for u,r in enumerate(z):
        allowed=d['shortlist'][u] if 'shortlist' in d else d['mask'][u]==0
        pool=[i for i in np.argsort(-r,kind='stable') if allowed[i]][:100]
        if not pool:continue
        rel=r/(r[pool].max()+1e-9);chosen=[]
        if m=='OriginalOrder':
            out[u,pool]=np.arange(len(pool),0,-1);continue
        while pool and len(chosen)<10:
            b=np.array(pool)
            if m=='MMR':bonus=-s[b][:,chosen].max(1) if chosen else np.zeros(len(b))
            else:
                share=(x[u]@tail+1)/(x[u].sum()+2)
                bonus=np.where(tail[b],share,1-share)*np.array([.5**sum(tail[h]==tail[i] for h in chosen) for i in b])
            i=pool.pop(int(np.argmax(.7*rel[b]+.3*bonus)));out[u,i]=10-len(chosen);chosen.append(i)
    return out

def scoring(m,d,x,task):
    rng=np.random.default_rng(42)
    a,b=x.shape
    pop=lambda w:np.broadcast_to(w,(a,b)).copy()
    if m=='Random':return rng.random(x.shape)
    if m=='MostPopular':
        if task=='R19':return pop(d['replies'].sum(0))
        if task in ('R10','R11'):return pop(d['orders'].sum((0,1)))
        return pop(x[d['train_rows']].sum(0) if 'train_rows' in d else x.sum(0))
    if m=='RecentPop':
        t=d['last'];return pop((x*(t>=np.quantile(t[x>0],.8))).sum(0))
    if m=='UserKNN':return keep(sim(x))@x
    if m=='ItemKNN':
        if task=='R09':return x@keep(sim(x[d['train_rows']].T))
        if task=='R11':
            return d['visible']@keep(sim(d['orders'].reshape(-1,b).T))
        return original(x)
    if m=='AsymKNN':
        n=np.maximum(1,x.sum(0))
        w=x.T@x/(n[:,None]**.3*n[None,:]**.7);np.fill_diagonal(w,0)
        return x@keep(w)
    if m=='ItemKNN-BM25':
        tf=x.T;length=tf.sum(1,keepdims=True)
        tf=tf*2.2/(tf+1.2*(.25+.75*length/max(1,length.mean())))
        tf*=np.log((b+1)/(x.sum(1)+.5))
        return x@keep(sim(tf))
    if m in ('KMeans-Pop', 'KMeans-UserKNN'):
        return cluster_scores(x, m)
    if m in ['P3α','RP3β']:
        w=rows(x.T)**.8@ (rows(x)**.8);np.fill_diagonal(w,0)
        if m=='RP3β':w/=np.maximum(1,x.sum(0))**.45
        return x@w
    if m=='EASE':
        p=np.linalg.inv(x.T@x+15*np.eye(b));w=-p/p.diagonal();np.fill_diagonal(w,0)
        return x@w
    if m=='SLIM':
        G=x.T@x;w=np.zeros_like(G);lr=1/(np.linalg.norm(G,ord=np.inf)+.2)
        for _ in range(22):
            w=np.maximum(0,w-lr*(G@w-G+.1*w+.1));np.fill_diagonal(w,0)
        return x@w
    if m=='iALS':return implicit(x)
    if m=='BPR-MF':return bpr(x,rng)
    if m=='AllEvents-BPR':
        if not d['events'].sum():raise ValueError('no secondary events')
        return bpr(np.maximum(x,d['events'].max(0)),rng)
    if m=='PureSVD':
        u,s,v=np.linalg.svd(x,full_matrices=False)
        return (u[:,:6]*s[:6])@v[:6]
    if m in ['GenreCos','TFIDF-Cos','CF+CBF','SwitchHybrid']:
        z=d['text'].copy() if m=='TFIDF-Cos' else d['V'].copy()
        if z.sum()==0:raise ValueError('no content')
        if m=='TFIDF-Cos':z*=1+np.log((b+1)/(1+(z>0).sum(0)))
        v=norm(z);cb=norm(x@v)@v.T
        if m in ('GenreCos','TFIDF-Cos'):return cb
        cf=norm(original(x))
        if m=='CF+CBF':return .6*cf+.4*norm(cb)
        return np.where((x.sum(0)<3)[None,:]|(x.sum(1)<4)[:,None],cb,cf)
    if m=='CohortPop':
        fit=d.get('train_rows',slice(None))
        w=d['U']@d['U'][fit].T
        return rows(w)@x[fit]+.1*pop(x[fit].mean(0))
    if m=='Markov-1':
        from prefixes import add_transitions
        seq=d['seq'];mat=np.zeros((b,b))
        for u in np.flatnonzero(d.get('train_rows',np.ones(a,bool))):
            valid=seq[u]>=0
            add_transitions(mat,seq[u,valid],d['clock'][u,valid] if 'clock' in d else None)
        if not mat.sum():raise ValueError('no transitions')
        transition=rows(mat)
        out=np.zeros_like(x,dtype=float)
        for u in np.flatnonzero(seq[:,-1]>=0):
            last=seq[u,-1:]
            if 'clock' in d:
                last=seq[u,(seq[u]>=0)&(d['clock'][u]==d['clock'][u,-1])]
            out[u]=transition[last].mean(0)
        return out
    if m in ['SKNN','V-SKNN','MentionKNN','PlaylistKNN']:
        if m=='MentionKNN' and 'contexts' in d:
            w=norm(x)@norm(d['contexts']).T
            return keep(w)@d['replies']
        z=x
        if m=='V-SKNN':
            z=np.zeros_like(x)
            for i,ss in enumerate(d['seq']):
                valid=ss[ss>=0]
                for j,t in enumerate(valid):z[i,t]=j+1
        w=norm(z)@norm(x).T;np.fill_diagonal(w,0)
        if 'train_rows' in d:w[:,~d['train_rows']]=0
        return keep(w)@(d['response'] if m=='MentionKNN' else x)
    if m in ['PersonalFreq','LastBasket','TIFU-KNN','CoVisit','Apriori-Lift']:
        o=d['orders'];flat=o.reshape(-1,b);flat=flat[flat.sum(1)>0]
        if m=='LastBasket':return o[:,-1]
        if m=='PersonalFreq':return o.sum(1)
        if m=='TIFU-KNN':
            # The compact sample has at most 12 baskets. Align short fixtures
            # to the same four groups, with the newest order on the right.
            recent=np.zeros((a,12,b))
            recent[:,-min(12,o.shape[1]):]=o[:,-12:]
            z=(recent.reshape(a,4,3,b)*np.array([.64,.8,1])[None,None,:,None]).mean(2)
            v=(z*(.75**np.arange(3,-1,-1))[None,:,None]).mean(1)
            dist=((v[:,None]-v)**2).sum(2);np.fill_diagonal(dist,np.inf)
            dist[:,~v.any(1)]=np.inf
            out=v.copy()
            for u,row in enumerate(dist):
                neighbours=np.argsort(row,kind='stable')[:5]
                neighbours=neighbours[np.isfinite(row[neighbours])]
                if neighbours.size:out[u]=.6*v[u]+.4*v[neighbours].mean(0)
            return out
        c=flat.T@flat;np.fill_diagonal(c,0)
        if m=='Apriori-Lift':
            support=flat.sum(0);c*=len(flat)/np.maximum(1,support[:,None]*support)
        return d['visible']@c
    if m=='TrackCooccur':
        c=x.T@x;np.fill_diagonal(c,0);return x@c
    if m in ('ContextPop','GeoPop'):
        if m=='ContextPop':
            h=((d['clock'][:,-1]//3600)%24).astype(int)//4
            z=((d['last']//3600)%24).astype(int)//4
            return np.stack([(x*(z==q)).sum(0) for q in h])
        g=d['coords'];dist=np.linalg.norm(g[d['seq'][:,-1].clip(min=0),None]-g,axis=2)
        return pop(x.sum(0))/(.01+dist)
    if m in ('FeasiblePop','RuleFilter','WeightedUtility','CaseKNN'):
        dist=np.linalg.norm(d['origin'][:,None]-d['coords'],axis=2)
        if m=='FeasiblePop':return pop(x.sum(0))
        if m=='RuleFilter':return pop(-np.arange(b,dtype=float))
        if m=='WeightedUtility':return .6*rows(x)@sim(x.T)-.2*np.log1p(dist)-.2*d['cost']
        features=np.column_stack([d['origin'],d['budget']])
        return keep(1/(.1+np.linalg.norm(features[:,None]-features,axis=2))-10*np.eye(a))@d['R']
    if m=='CMF':
        origin=d['source'];both=np.column_stack([x,origin])
        u,s,v=np.linalg.svd(both,full_matrices=False);return (u[:,:6]*s[:6])@v[:6,:b]
    if m in ('MeanGroup','LeastMisery'):
        z=d['individual'];w=d['members'];scores=rows(z@keep(sim(z.T)))
        if m=='MeanGroup':return rows(w)@scores
        return np.stack([scores[row>0].min(0) for row in w])
    if m in ('MMR','LongTail-xQuAD','OriginalOrder'):return rerank(m,d,x)
    if m in ('GlobalMean','Bias','BiasedMF','UserKNN-Means','ItemKNN-Means','NMF','CoClustering','SlopeOne','SVD++','BPMF','MF-Naive','IPS-MF'):
        return explicit(m,d,x,rng)
    if m in ('UniformPolicy','SoftmaxPolicy','GreedyPolicy','LinUCB'):
        if m=='UniformPolicy':return np.ones_like(x)/b
        obs=d['logged'];arm=obs[:,0].astype(int)
        q=np.bincount(arm,weights=obs[:,1],minlength=b)/np.maximum(1,np.bincount(arm,minlength=b))
        if m=='SoftmaxPolicy':return rows(pop(np.exp(q)))
        if m=='LinUCB':
            z=d['itemctx'];z=np.column_stack([np.ones(b),z[:,:16]])
            f=z[arm];p=np.linalg.inv(f.T@f+np.eye(f.shape[1]))
            q=z@p@f.T@obs[:,1]+.2*np.sqrt(np.maximum(0,((z@p)*z).sum(1)))
        return pop(np.eye(b)[np.argmax(q)])
    from neural import model
    return model(m,d,x,task)
