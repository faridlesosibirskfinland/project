"""Mechanisms requiring separate side data. Contract probes use labelled artificial tensors only."""
from neural import T,nn,F,train,init,f,ids,unit,pairs,propagation,normalize
import numpy as np
def run(m,d,x):
    a,b=x.shape;k=8;u,v=init(a),init(b)
    if m in ('SocialMF','TrustSVD'):
        trust=f(d['trust']);w=init(a);aux=init(b);r=f(d['R']);ym=r[x>0].mean()
        bias=init(a,1);ib=init(b,1)
        def step(tr):
            if m=='SocialMF':
                reg=F.mse_loss(normalize(trust)@u,u);z=u
            else:
                z=u+x@aux/x.sum(1,keepdim=True).clamp(min=1).sqrt()+trust@w/trust.sum(1,keepdim=True).clamp(min=1).sqrt()
                reg=F.mse_loss((u@w.T)[trust>0],trust[trust>0])+.01*(w.square().mean()+aux.square().mean())
            s=z@v.T+ym+bias+ib.T
            return s,F.mse_loss(s[x>0],r[x>0])+.1*reg
        return train([u,v,w,aux,bias,ib],step)
    if m in ('VBPR','MMGCN','FREEDOM'):
        vis=unit(f(d['images']));txt=unit(f(d['language']))
        V=nn.Linear(vis.shape[1],k);L=nn.Linear(txt.shape[1],k);pref=init(a)
        def knn(q):
            h=q@q.T;h.fill_diagonal_(-1)
            return T.zeros_like(h).scatter(1,h.topk(5).indices,1/5.)
        freeze=.5*knn(vis)+.5*knn(txt)
        def step(tr):
            if m=='VBPR':s=u@v.T+pref@V(vis).T
            elif m=='MMGCN':
                g=propagation(x);s=0
                for z in [V(vis),L(txt)]:
                    item=F.leaky_relu(z+v+g.T@u)
                    user=F.leaky_relu(u+g@item)
                    s=s+user@item.T
            else:
                g=propagation(x)
                if tr:g=propagation(x*(T.rand_like(x)<(.6+.4*g)))
                item=v+g.T@u+freeze@v;user=u+g@v
                s=user@item.T
                return s,pairs(s,x)+.1*(pairs(user@V(vis).T,x)+pairs(user@L(txt).T,x))
            return s,pairs(s,x)
        return train([u,v,V,L,pref],step)
    if m in ('KBRD','KGSF'):
        triples=ids(d['kg']);h=triples[:,0];_,r=triples[:,1].unique(return_inverse=True);_,t=triples[:,2].unique(return_inverse=True)
        w=init(int(t.max())+1);rel=init(int(r.max())+1,k*k);att=nn.Linear(k,1)
        fit=T.as_tensor(d['train_rows'],dtype=T.bool) & f(d['response']).any(1)
        if not fit.any():raise ValueError('no training replies')
        params=[v,w,rel,att]
        if m=='KGSF':
            graph=f(d['word_graph']);words=init(len(graph));gate=nn.Linear(2*k,1);params.extend([words,gate])
        def step(tr):
            msg=T.einsum('ij,ijk->ik',w[t],rel[r].view(-1,k,k))
            entities=F.relu(v+T.zeros_like(v).index_add(0,h,msg))
            alpha=att(entities).T.expand(a,-1).masked_fill(x==0,-1e5).softmax(1)
            z=alpha@entities;reg=0
            if m=='KGSF':
                q=normalize(f(d['word_context']))@(normalize(graph)@words)
                reg=F.cross_entropy(unit(z[fit])@unit(q[fit]).T,T.arange(int(fit.sum())))
                g=gate(T.cat([z,q],1)).sigmoid();z=z*g+q*(1-g)
            score=z@entities.T
            return score,F.binary_cross_entropy_with_logits(score[fit],f(d['response'])[fit])+.05*reg
        return train(params,step)
    if m in ('NRMS','NAML','LSTUR'):
        title=ids(d['title']);extra=ids(d['abstract']);topic=ids(d['topic'])
        token=nn.Embedding(int(T.cat([title,extra],1).max())+1,k)
        topicvec=nn.Embedding(int(topic.max())+1,k)
        att=nn.MultiheadAttention(k,2,batch_first=True);hist=nn.MultiheadAttention(k,2,batch_first=True)
        pool=nn.Linear(k,1);conv=nn.Conv1d(k,k,3,padding=1);gru=nn.GRU(k,k,batch_first=True)
        seq=ids(d['seq']);valid=seq>=0
        def avg(z):return (pool(z).softmax(1)*z).sum(1)
        def cnn(z):return avg(F.relu(conv(token(z).transpose(1,2))).transpose(1,2))
        def step(tr):
            if m=='NRMS':
                q=token(title);news=avg(att(q,q,q)[0])
            elif m=='NAML':news=avg(T.stack([cnn(title),cnn(extra),topicvec(topic)],1))
            else:news=cnn(title)+topicvec(topic)
            clicks=news[seq.clamp(min=0)]*valid[:,:,None]
            if m=='NRMS':profile=avg(hist(clicks,clicks,clicks,key_padding_mask=~valid)[0])
            elif m=='NAML':profile=avg(clicks)
            else:profile=gru(clicks,u[None])[1][0]
            s=profile@news.T
            return s,F.binary_cross_entropy_with_logits(s,f(d['clicks']))
        return train([token,topicvec,att,hist,pool,conv,gru,u],step)
    if m=='PastCTR':return ((f(d['history_clicks'])+1)/(f(d['impressions'])+2)).expand(a,b).numpy()
    if m in ('LightGBM','LambdaMART'):
        from mag_numeric import load_booster
        gb=load_booster()
        X=d['fields'].reshape(a*b,-1);y=d['clicks'].ravel().astype(int)
        rank=m=='LambdaMART'
        dataset=gb.Dataset(X,label=y,group=([b]*a if rank else None))
        cfg=dict(objective='lambdarank' if rank else 'binary',verbosity=-1,num_threads=1,min_data_in_leaf=2,num_leaves=5,seed=8)
        return gb.train(cfg,dataset,num_boost_round=4).predict(X,num_threads=1).reshape(a,b)
    if m in ('PriorCTR','LR','FFM','FM','Wide&Deep','DeepFM','DCN-V2','AutoInt'):
        y=f(d['clicks']).flatten();z=ids(d['fields']).reshape(a*b,-1)
        if m=='PriorCTR':return T.full_like(x,y.mean()).numpy()
        fields=z.shape[1];q=int(z.max())+1
        z=z+q*T.arange(fields)
        dense=nn.Embedding(fields*q,k);lin=nn.Embedding(fields*q,1);ffm=nn.Embedding(fields*q,fields*k)
        deep=nn.Sequential(nn.Linear(fields*k,16),nn.ReLU(),nn.Linear(16,1))
        cross=nn.Linear(fields*k,fields*k);gate=nn.MultiheadAttention(k,2,batch_first=True);head=nn.Linear(fields*k,1)
        def step(tr):
            w=dense(z);h=w.flatten(1);score=lin(z).sum(1).ravel()
            fm=.5*(w.sum(1).square()-w.square().sum(1)).sum(1)
            if m in ('FM','DeepFM'):score=score+fm
            if m in ('Wide&Deep','DeepFM'):score=score+deep(h).ravel()
            if m=='FFM':
                V=ffm(z).view(-1,fields,fields,k)
                score=score+sum((V[:,i,j]*V[:,j,i]).sum(1) for i in range(fields) for j in range(i))
            if m=='DCN-V2':score=score+head(h*cross(h)+h).ravel()+deep(h).ravel()
            if m=='AutoInt':score=score+head(F.relu(w+gate(w,w,w)[0]).flatten(1)).ravel()
            return score.sigmoid().view(a,b),F.binary_cross_entropy_with_logits(score,y)
        return train([dense,lin,ffm,deep,cross,gate,head],step)
    if m in ('MyopicPolicy','DDPG'):
        import copy
        # The contract tests the transition update. Actual X08 also requires a validated simulator.
        state=f(d['state']);nextstate=f(d['nextstate']);act=f(d['action']);reward=f(d['reward'])
        if m=='MyopicPolicy':
            return F.one_hot(f(d['immediate']).argmax(1),b).float().numpy()
        actor=nn.Sequential(nn.Linear(state.shape[1],16),nn.ReLU(),nn.Linear(16,b),nn.Softmax(1))
        critic=nn.Sequential(nn.Linear(state.shape[1]+b,16),nn.ReLU(),nn.Linear(16,1))
        ta=copy.deepcopy(actor);tc=copy.deepcopy(critic)
        for _ in range(2):
            with T.no_grad():target=reward+.9*tc(T.cat([nextstate,ta(nextstate)],1)).flatten()
            for model,loss in [(critic,F.mse_loss(critic(T.cat([state,act],1)).flatten(),target)),(actor,None)]:
                if loss is None:loss=-critic(T.cat([state,actor(state)],1)).mean()
                model.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
                with T.no_grad():
                    for p in model.parameters():p.add_(p.grad,alpha=-.03)
            with T.no_grad():
                for frozen,trained in [(ta,actor),(tc,critic)]:
                    for q,z in zip(frozen.parameters(),trained.parameters()):q.lerp_(z,.05)
        return actor(state).detach().numpy()
    raise NotImplementedError(m)
