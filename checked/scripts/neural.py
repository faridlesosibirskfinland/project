"""Small trainable CPU graphs. See TIERS.md for reduced variants and required extra inputs."""
import numpy as np
import torch as T
from torch import nn
from torch.nn import functional as F
T.set_num_threads(1)
def f(x):return T.as_tensor(x,dtype=T.float32)
def ids(x):return T.as_tensor(x,dtype=T.long)
def unit(x):return F.normalize(x,dim=-1)
def normalize(x):
    return x/x.sum(-1,keepdim=True).clamp(min=1)
def propagation(x):
    return x/x.sum(0,keepdim=True).clamp(min=1).sqrt()/x.sum(1,keepdim=True).clamp(min=1).sqrt()
def features(z):
    return T.cat(z,dim=1) if z else None
def cat(A,B):
    return T.cat([A[:,None,:].expand(-1,len(B),-1),B[None,:,:].expand(len(A),-1,-1)],2)
def pairs(s,x):
    valid=(x.sum(1)>0)&(x.sum(1)<x.shape[1])
    if not valid.any():raise ValueError('no pairwise examples')
    pos=T.multinomial(x[valid],1);neg=T.multinomial(1-x[valid],1)
    return F.softplus(s[valid].gather(1,neg)-s[valid].gather(1,pos)).mean()
def train(parts,fn):
    params=[]
    for p in parts:
        if isinstance(p,nn.Module):params.extend(p.parameters())
        else:params.append(p)
    from learn03 import snapshot, record_step
    for _ in range(2):
        for p in params:p.grad=None
        y,loss=fn(True)
        if not T.isfinite(loss):raise ValueError('nonfinite objective')
        loss.backward()
        if not any(z.grad is not None and T.count_nonzero(z.grad) for z in params):
            raise ValueError('no optimization signal')
        nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
        with T.no_grad():
            before = snapshot(params)
            for z in params:
                if z.grad is not None:z.add_(z.grad,alpha=-.04)
            record_step(params, before)
    for p in parts:
        if isinstance(p,nn.Module):p.eval()
    with T.no_grad():out=fn(False)[0]
    return out.detach().cpu().numpy().astype(float)

def init(n,k=8):return nn.Parameter(T.randn(n,k)*.15)

def model(name,d,xx,task):
    T.manual_seed(48)
    x=f(xx);a,b=x.shape;k=8
    u,v=init(a),init(b)
    if name in ('NeuMF','IndNeuMF','MONeuMF','NeuCMFi'):
        aspect=name in ('IndNeuMF','MONeuMF')
        h=f(d['side']) if aspect or name=='NeuCMFi' else None
        outs=1+h.shape[1] if aspect else 1
        e,g=init(a),init(b)
        separate=name=='IndNeuMF'
        def net():return nn.Sequential(nn.Linear(2*k+(h.shape[1] if name=='NeuCMFi' else 0),16),nn.ReLU(),nn.Linear(16,k),nn.ReLU())
        layers=nn.ModuleList([net() for _ in range(outs if separate else 1)])
        pred=nn.ModuleList([nn.Linear(2*k,1) for _ in range(outs)])
        def step(tr):
            if h is None:
                z=cat(e,g);prod=u[:,None]*v
                logits=pred[0](T.cat([prod,layers[0](z)],-1)).squeeze(-1)
                return logits,F.binary_cross_entropy_with_logits(logits,x)
            obs=f(d['pairs']);i,j=obs[:,:2].long().T;target=obs[:,2,None]
            z=T.cat([e[i],g[j]],1);prod=u[i]*v[j]
            if aspect:target=T.cat([target,h],1)
            else:z=T.cat([z,h],1)
            s=T.cat([pred[t](T.cat([prod,layers[t if separate else 0](z)],1)) for t in range(outs)],1)
            return s,F.mse_loss(s,target)
        return train([u,v,e,g,layers,pred],step)
    if name in ('FM','ContextFM','DemoFM') and task!='X05':
        if name=='DemoFM':
            U=f(d['U']);design=T.cat([U[:,None,:].expand(a,b,-1),T.eye(b)[None].expand(a,b,b)],2).reshape(a*b,-1)
            target=x.flatten()
        else:
            obs=f(d['pairs']);i,j=obs[:,:2].long().T
            design=T.cat([T.eye(a)[i],T.eye(b)[j]],1);target=obs[:,2]
            if name=='ContextFM':design=T.cat([design,f(d['side'])],1)
        w=init(design.shape[1]);linear=nn.Linear(design.shape[1],1)
        def step(tr):
            s=linear(design).flatten()+.5*((design@w).square()-design.square()@w.square()).sum(1)
            if name=='DemoFM':
                return s.view(a,b),F.binary_cross_entropy_with_logits(s[b*4:],target[b*4:])
            return s,F.mse_loss(s,target)
        return train([w,linear],step)
    if name in ('Two-Tower','TextEncoder-Cos','LightFM'):
        A=T.eye(a);B=T.eye(b)
        if task=='R05':A=unit(f(d['U']))
        if task=='R06' and 'V' not in d:raise KeyError('cold item features')
        if 'V' in d and task in ('R03','R04','R06','R23'):B=unit(f(d['V']))
        def loss(s):
            if task=='R06':
                fit=T.as_tensor(d['train_items'])
                return pairs(s[:,fit],x[:,fit])
            return pairs(s,x)
        if name=='TextEncoder-Cos':
            t=f(d['text'])
            if not t.sum():raise ValueError('missing tokens')
            enc=nn.Sequential(nn.Linear(t.shape[1],16),nn.Tanh(),nn.Linear(16,k))
            def step(tr):
                item=unit(enc(t));scores=unit(x@item)@item.T
                return scores,pairs(scores,x)
            return train([enc],step)
        if name=='LightFM':
            U=init(A.shape[1]);V=init(B.shape[1]);bias=init(A.shape[1],1);ib=init(B.shape[1],1)
            def step(tr):
                s=(A@U)@(B@V).T+A@bias+(B@ib).T
                return s,loss(s)
            return train([U,V,bias,ib],step)
        qa=nn.Sequential(nn.Linear(A.shape[1],16),nn.ReLU(),nn.Linear(16,k))
        qb=nn.Sequential(nn.Linear(B.shape[1],16),nn.ReLU(),nn.Linear(16,k))
        def step(tr):
            s=unit(qa(A))@unit(qb(B)).T
            return s,loss(s)
        return train([qa,qb],step)
    if name in ('MultiDAE','MultiVAE','RecVAE','DiffRec'):
        vae=name in ('MultiVAE','RecVAE')
        enc=nn.Sequential(nn.Linear(b+int(name=='DiffRec'),24),nn.Tanh(),nn.Linear(24,2*k if vae else k))
        dec=nn.Linear(k,b)
        with T.no_grad():old=enc(unit(x)).chunk(2,dim=-1) if vae else None
        def step(tr):
            if name=='DiffRec':
                def denoise(z,tt):return dec(enc(T.cat([z,tt],1)))
                t=T.rand(a,1)*.8+.05 if tr else T.ones(a,1)*.1
                noisy=(1-t).sqrt()*x+t.sqrt()*T.randn_like(x) if tr else x
                s=denoise(noisy,t)
                if not tr:
                    for q in (.05,.01):s=denoise(.5*s+.5*x,t*0+q)
                return s,F.mse_loss(s,x)
            z=enc(F.dropout(unit(x),p=.2,training=tr));reg=0
            if vae:
                mu,lv=z.chunk(2,dim=-1)
                z=mu+T.randn_like(mu)*T.exp(.5*lv) if tr else mu
                reg=.5*(mu.square()+lv.exp()-1-lv).sum(1).mean()*.1
                if name=='RecVAE':
                    def pdf(m,l):return -.5*((z-m).square()*T.exp(-l)+l).sum(1)
                    prior=T.stack([-.5*z.square().sum(1),pdf(*old),-.5*(z.square()/10+np.log(10)).sum(1)],1)
                    prior=(prior+T.tensor([.15,.75,.10]).log()).logsumexp(1)
                    reg=(.01*x.sum(1)*(pdf(mu,lv)-prior)).mean()
            s=dec(z)
            return s,-(F.log_softmax(s,1)*x).sum(1).mean()+reg
        return train([enc,dec],step)
    if name in ('LightGCN','NGCF','SGL','MBGCN','GC-MC'):
        transform=nn.Linear(k,k);bi=nn.Linear(k,k);params=[u,v]
        if name=='NGCF':params.extend([transform,bi])
        if name=='MBGCN':
            mats=[propagation(f(e)) for e in d['events']]
            if not any(m.sum()>0 for m in mats):raise ValueError('no auxiliary edges')
            weight=init(len(mats),1);params.append(weight)
        if name=='GC-MC':
            R=f(d['R']);values=T.unique(R[x>0]);rel=nn.ModuleList(nn.Linear(k,k) for _ in values)
            q=init(len(values),k*k);params.extend([rel,q])
        def graph(g):
            s=propagation(g);z=T.cat([u,v]);layers=[z]
            for _ in range(2):
                msg=T.cat([s@z[a:],s.T@z[:a]])
                z=unit(F.leaky_relu(transform(msg+z)+bi(msg*z))) if name=='NGCF' else msg
                layers.append(z)
            return T.stack(layers).mean(0)
        def step(tr):
            if name=='GC-MC':
                z=T.cat([u,v]);messages=[]
                for val,l in zip(values,rel):
                    g=propagation((R==val)*x);messages.append(l(T.cat([g@v,g.T@u])))
                h=F.relu(sum(messages));logits=T.einsum('uk,rkl,il->uir',h[:a],q.view(-1,k,k),h[a:])
                return logits.softmax(2)@values,F.cross_entropy(logits[x>0],T.searchsorted(values,R[x>0]))
            z=graph(x)
            if name=='MBGCN':
                for w,g in zip(weight.softmax(0),mats):
                    z=z+w*T.cat([g@v,g.T@g@v])
            s=z[:a]@z[a:].T;loss=pairs(s,x)
            if name=='SGL' and tr:
                h=[unit(graph(x*(T.rand_like(x)>.2))) for _ in range(2)]
                loss=loss+.1*F.cross_entropy(h[0]@h[1].T/.2,T.arange(a+b))
            return s,loss
        return train(params,step)
    if name=='IRGAN':
        gu,gv=init(a),init(b)
        def step(tr):
            disc=u@v.T;gen=gu@gv.T;prob=gen.softmax(1)
            fake=T.multinomial(prob,1);pos=disc[x>0]
            reward=disc.gather(1,fake).sigmoid().detach()
            loss=F.softplus(-pos).mean()+F.softplus(disc.gather(1,fake)).mean()-(reward*gen.log_softmax(1).gather(1,fake)).mean()
            return disc,loss
        return train([gu,gv,u,v],step)
    if name in ('EMCDR','CoNet'):
        source=f(d['source']);h=init(a);g=init(source.shape[1])
        M=nn.Linear(k,k);N=nn.Linear(k,k)
        if not ((source.sum(1)>0)&(x.sum(1)>0)).any():raise ValueError('no shared training users')
        def step(tr):
            target=M(h)
            if name=='EMCDR':
                loss=pairs(h@g.T,source)+pairs(u@v.T,x)+F.mse_loss(target,u.detach())
                return target@v.T,loss
            target=F.relu(target+u)@v.T
            return target,pairs(target,x)+pairs(F.relu(h+N(u))@g.T,source)
        return train([u,v,h,g,M,N],step)
    if name=='GroupIM':
        w=f(d['members']);z=f(d['individual'])
        if z.sum()==0 or not w.sum(1).min():raise ValueError('members')
        enc=nn.Linear(b,k);att=nn.Linear(k,1);head=nn.Linear(k,b)
        def step(tr):
            h=T.tanh(enc(z));a1=att(h).T.expand(len(w),-1).masked_fill(w==0,-1e5)
            group=a1.softmax(1)@h
            s=head(group);logit=group@h.T
            return s,-(x*s.log_softmax(1)).mean()+F.binary_cross_entropy_with_logits(logit,w)+F.binary_cross_entropy_with_logits(head(h),z)
        return train([enc,att,head],step)
    if name in ('CKE','KGCN','KGAT','RippleNet'):
        e=ids(d['kg'])
        if len(e)==0:raise ValueError('no aligned triples')
        head=e[:,0];_,rid=e[:,1].unique(return_inverse=True);_,tid=e[:,2].unique(return_inverse=True)
        rel=init(int(rid.max())+1);tail=init(int(tid.max())+1);linear=nn.Linear(k,k)
        if name=='RippleNet' and not x[:,head].sum():raise ValueError('no reachable edges')
        def step(tr):
            H=v[head];R=rel[rid];Z=tail[tid];joint=H+R
            kg=F.softplus((joint-Z).square().sum(1)-(joint-Z.roll(1,0)).square().sum(1)).mean()
            if name=='CKE':
                scores=u@v.T
            elif name=='RippleNet':
                # One-hop memory conditioned on a candidate item, diagonal relation matrices.
                out=[]
                for j in range(a):
                    sel=x[j,head]>0
                    if not sel.any():out.append((u[j]@v.T)*0);continue
                    att=(v@(H[sel]*R[sel]).T).softmax(1)
                    out.append(((att@Z[sel])*v).sum(1))
                scores=T.stack(out)
            elif name=='KGCN':
                weights=(u@R.T).clamp(-8,8).exp()
                agg=T.zeros((a,b,k)).index_add(1,head,weights[:,:,None]*Z)
                total=T.zeros((a,b)).index_add(1,head,weights)
                item=T.tanh(linear(v+agg/total.clamp(min=1e-8)[:,:,None]))
                scores=(u[:,None]*item).sum(-1)
            else:
                att=(T.tanh(joint)*Z).sum(1).exp()
                neigh=T.zeros_like(v).index_add(0,head,att[:,None]*Z)
                denom=T.zeros(b).index_add(0,head,att)
                item=F.leaky_relu(linear(v+neigh/denom.clamp(min=1e-8)[:,None]+propagation(x).T@u))
                scores=(u+propagation(x)@v)@item.T
            return scores,pairs(scores,x)+.1*kg
        return train([u,v,rel,tail,linear],step)
    if name=='DREAM':
        O=f(d['orders']);rnn=nn.RNN(k,k,batch_first=True)
        valid=O.any(2)
        fit=valid[:,:-1]&valid[:,1:]
        if not fit.any():raise ValueError('no completed basket transition')
        def step(tr):
            z=(O[:,:,:,None]*v).masked_fill(O[:,:,:,None]==0,-1e6).max(2).values
            z=T.where(z< -1e5,T.zeros_like(z),z)
            h=T.zeros(1,a,k);states=[]
            for j in range(O.shape[1]):
                _,next_h=rnn(z[:,j:j+1],h)
                h=T.where(valid[:,j][None,:,None],next_h,h)
                states.append(h[0])
            s=T.stack(states,1)@v.T
            return s[:,-1],F.binary_cross_entropy_with_logits(s[:,:-1][fit],O[:,1:][fit])
        return train([v,rnn],step)
    if name in ('FPMC','GRU4Rec','Caser','SASRec','BERT4Rec','RepeatNet','NARM','SR-GNN','STAN','TIGER','P5'):
        from sequence import run
        return run(name,d,x)
    from special import run
    return run(name,d,x)
