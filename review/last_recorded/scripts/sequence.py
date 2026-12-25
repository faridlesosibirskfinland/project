"""Small CPU sequence architectures for engineering checks of sequence-to-catalogue scoring."""
from neural import T,nn,F,train,f,ids,init,normalize,unit
from prefixes import history, compact, add_transitions
import numpy as np


def views(d, b):
    """Train on the last *visible* time group, predict from all visible IDs."""
    seq, clock, valid = history(d)
    fit = d.get('train_rows', np.ones(len(seq), bool))
    earlier = valid & (clock < clock[:, -1:]) & fit[:, None]
    target = valid & ~earlier & earlier.any(1)[:, None]
    u, j = np.nonzero(target)
    if not len(u):
        raise ValueError('no earlier training transition')
    counts = np.zeros((len(seq), b))
    np.add.at(counts, (u, seq[u, j]), 1)
    labels = f(counts / counts.sum(1, keepdims=True).clip(min=1))
    # Keep the entire prepared window. Padding must not change kernel sizes.
    width = max(24, int(valid.sum(1).max()))
    def pack(mask):
        s, c = compact(seq, clock, mask)
        loc = np.full((len(s), width), -1)
        times = np.zeros_like(loc, dtype=float)
        size = min(width, s.shape[1])
        loc[:, -size:] = s[:, -size:]
        times[:, -size:] = c[:, -size:]
        return ids(loc.clip(min=0)), T.as_tensor(loc >= 0), times
    return (pack(valid), pack(earlier)), labels


def causal_mask(valid):
    width = valid.shape[1]
    mask = T.ones(width, width, dtype=T.bool).triu(1) | ~valid[:, None, :]
    # Padding queries can attend only to themselves, avoiding all-masked NaNs.
    mask.diagonal(dim1=1, dim2=2).fill_(False)
    return mask.repeat_interleave(2, dim=0)

def run(name,d,x):
    a,b=x.shape;k=8
    batches,y=views(d,b)
    n=batches[0][0].shape[1]+1
    ok=y.sum(1)>0
    e=init(b);w=init(b);pos=init(n);record=[e,w]
    def finish(s,tr):return s,F.cross_entropy(s[ok],y[ok]) if tr else None
    if name=='FPMC':
        user=init(a);prev=init(b)
        def step(tr):
            loc,valid,_=batches[tr]
            return finish((user*ok[:,None])@e.T+(prev[loc[:,-1]]*valid[:,-1:])@w.T,tr)
        return train([user,prev,e,w],step)
    if name in ('GRU4Rec','NARM','RepeatNet'):
        gru=nn.GRU(k,k,batch_first=True);att=nn.Linear(2*k,1);mix=nn.Linear(2*k,k);gate=nn.Linear(k,1)
        def step(tr):
            loc,valid,_=batches[tr]
            state=T.zeros(1,a,k);states=[]
            for j in range(n-1):
                _,new_state=gru(e[loc[:,j:j+1]],state)
                state=T.where(valid[:,j][None,:,None],new_state,state)
                states.append(state[0])
            h=T.stack(states,1);z=h[:,-1]
            if name=='GRU4Rec':return finish(z@w.T,tr)
            raw=att(T.cat([h,z[:,None].expand_as(h)],-1).tanh()).squeeze(-1)
            alpha=raw.masked_fill(~valid,-1e5).softmax(1)
            combined=mix(T.cat([z,(h*alpha[:,:,None]).sum(1)],1))
            s=combined@w.T
            if name=='NARM':return finish(s,tr)
            freq=T.zeros_like(x).scatter_add(1,loc,alpha*valid)
            new=s.masked_fill(freq>0,-1e5).softmax(1);p=gate(z).sigmoid()
            p=T.where((freq>0).all(1,keepdim=True),1.,p)*valid.any(1,keepdim=True)
            return finish((p*freq+(1-p)*new).clamp(min=1e-12).log(),tr)
        return train(record+[gru,att,mix,gate],step)
    if name=='Caser':
        horiz=nn.Conv2d(1,6,(3,k));vertical=nn.Conv2d(1,2,(n-1,1))
        user=init(a);join=nn.Linear(k+6+2*k,k)
        def step(tr):
            loc,valid,_=batches[tr]
            t=(e[loc]*valid[:,:,None])[:,None]
            h=F.relu(horiz(t)).flatten(2).masked_fill(~valid[:,None,2:],0).max(2).values
            return finish(join(T.cat([h,vertical(t).flatten(1),user*ok[:,None]],1))@w.T,tr)
        return train(record+[horiz,vertical,user,join],step)
    if name in ('SASRec','BERT4Rec'):
        block=nn.TransformerEncoderLayer(k,2,24,dropout=0.,batch_first=True)
        mask_vector=init(1)
        def step(tr):
            loc,valid,_=batches[tr]
            z=(e[loc]+pos[:-1])*valid[:,:,None]
            if name=='BERT4Rec':
                z=T.cat([z,(mask_vector+pos[-1]).expand(a,1,k)],dim=1)
                h=block(z,src_key_padding_mask=T.cat([~valid,T.zeros(a,1,dtype=T.bool)],1))
            else:
                h=block(z,src_mask=causal_mask(valid))
            return finish(h[:,-1]@w.T,tr)
        return train(record+[pos,block,mask_vector],step)
    if name=='SR-GNN':
        cell=nn.GRUCell(2*k,k);join=nn.Linear(2*k,k)
        graphs=[]
        for loc,valid,times in batches:
            graph=np.zeros((a,b,b),dtype=np.float32)
            for u,mask in enumerate(valid.numpy()):
                add_transitions(graph[u],loc[u].numpy()[mask],times[u,mask])
            graphs.append(f(graph))
        def step(tr):
            loc,valid,_=batches[tr]
            adj=graphs[tr]
            msg=T.cat([normalize(adj)@e,normalize(adj.transpose(1,2))@e],2)
            v=cell(msg.flatten(0,1),e.repeat(a,1)).reshape(a,b,k)
            h=v[T.arange(a)[:,None],loc];last=h[:,-1]
            att=(h*last[:,None]).sum(-1).masked_fill(~valid,-1e5).softmax(1)
            z=join(T.cat([last,(h*att[:,:,None]).sum(1)],1))
            return finish(z@w.T,tr)
        return train(record+[cell,join],step)
    if name=='STAN':
        g=f(d['coords'])
        weights=init(1,3)
        def step(tr):
            loc,valid,times=batches[tr]
            distances=T.cdist(g[loc],g[loc])
            dt=f(np.abs(times[:,:,None]-times[:,None,:])/3600.)
            s1,s2,s3=weights[0].sigmoid()
            z=e[loc]
            r=(z@z.transpose(1,2)-s1*distances.log1p()-s2*dt.log1p()).masked_fill(~valid[:,None,:],-1e5)
            h=r.softmax(2)@z
            geo=T.cdist(g[loc],g).log1p()
            score=(h@w.T-s3*geo-s2*dt[:,-1,:,None].log1p())*valid[:,:,None]
            return finish(score.sum(1),tr)
        return train(record+[weights],step)
    if name in ('TIGER','P5'):
        # Experimental small generators. No pretrained P5 weights or author TIGER code.
        net=nn.Transformer(k,2,1,1,dim_feedforward=16,dropout=0.,batch_first=True)
        token=nn.Embedding(64,k);out=nn.Linear(k,64)
        if name=='TIGER':
            text=unit(f(d['text']))
            if not text.sum():raise ValueError('no item features')
            enc=nn.Linear(text.shape[1],k);dec=nn.Linear(k,text.shape[1]);book=init(16);book2=init(16)
            def quant(tr):
                z=enc(text);c=T.cdist(z,book).argmin(1);delta=z-book[c]
                t=T.cdist(delta,book2).argmin(1)
                h=book[c]+book2[t]
                loss=F.mse_loss(dec(z+(h-z).detach()),text)+F.mse_loss(h,z.detach())+.2*F.mse_loss(h.detach(),z)
                return T.stack([c,t+16],1).float(),loss
            code=ids(train([enc,dec,book,book2],quant))
        else:
            code=T.tensor([[int(c) for c in ('%03d'%i)] for i in range(b)])
        def step(tr):
            loc,valid,_=batches[tr]
            source=token(code[loc]).mean(2)+pos[:-1]
            prompt=token(T.full((a,1),62 if name=='TIGER' else 61,dtype=T.long))
            src=T.cat([prompt,source*valid[:,:,None]],1)
            pad=T.cat([T.zeros(a,1,dtype=T.bool),~valid],1)
            causal=T.ones(code.shape[1],code.shape[1],dtype=T.bool).triu(1)
            if tr:
                users,items=y.nonzero(as_tuple=True)
                tgt=code[items]
                inp=T.cat([prompt[users],token(tgt[:,:-1])],1)
                z=net(src[users],inp,tgt_mask=causal,src_key_padding_mask=pad[users],
                      memory_key_padding_mask=pad[users])
                pred=out(z)
                loss=F.cross_entropy(pred.transpose(1,2),tgt,reduction='none').mean(1)
                return pred,(loss*y[users,items]).sum()/ok.sum()
            # Teacher-force candidate prefixes only, never the evaluation target.
            mem=net.encoder(src,src_key_padding_mask=pad);scores=[]
            for j in range(0,b,16):
                chunk=code[j:j+16];q=len(chunk)
                tgt=chunk.repeat(a,1)
                inp=T.cat([prompt.repeat_interleave(q,0),token(tgt[:,:-1])],1)
                h=net.decoder(inp,mem.repeat_interleave(q,0),tgt_mask=causal,
                              memory_key_padding_mask=pad.repeat_interleave(q,0))
                score=out(h).log_softmax(-1).gather(2,tgt[:,:,None]).sum(1)
                scores.append(score.reshape(a,q))
            return T.cat(scores,1),None
        return train([net,token,out,pos],step)
    raise NotImplementedError(name)
