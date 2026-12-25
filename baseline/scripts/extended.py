"""Additional profile input checks. Never deserialize pickled objects."""
import numpy as np
from collections import Counter
import csv
def verify(test,msg):
    if not test:raise ValueError(msg)
def make(p,files):
    if p=='EP':
        ratings=np.loadtxt(files[0],dtype=int)
        edges=np.loadtxt(files[1],dtype=int)
        verify(ratings.shape==(664824,3) and edges.shape==(487183,3),'Epinions counts')
        verify(len(np.unique(ratings[:,0]))==40163 and len(np.unique(ratings[:,1]))==139738,'ratings domains')
        verify(np.min(ratings[:,2])==1 and np.max(ratings[:,2])==5 and np.all(edges[:,2]==1),'Epinions scale')
        u={j:i for i,(j,_) in enumerate(Counter(ratings[:,0]).most_common(64))}
        focus=ratings[np.isin(ratings[:,0],list(u))]
        items={j:i for i,(j,_) in enumerate(Counter(focus[:,1]).most_common(160))}
        r=np.zeros((len(u),len(items)));g=np.zeros((len(u),len(u)))
        for a,b,v in focus:
            if b in items:r[u[a],items[b]]=v
        for a,b,v in edges[np.isin(edges[:,0],list(u))]:
            if b in u:g[u[a],u[b]]=v
        verify(g.sum()>0 and (r>0).sum()>10,'no shared trust subgraph')
        return dict(nrows=np.array(len(focus)),R=r,mask=(r>0).astype(float),trust=g)
    if p in ('MB','MS'):
        image=np.load(files[1],mmap_mode='r',allow_pickle=False);text=np.load(files[2],mmap_mode='r',allow_pickle=False)
        with open(files[3],encoding='utf-8-sig',newline='') as h:
            keys=[int(z['itemID']) for z in csv.DictReader(h,delimiter='\t')]
        verify(sorted(keys)==list(range(len(keys))),'item index gap or duplicate')
        verify(image.shape==(len(keys),4096) and text.shape==(len(keys),384),'feature rows or dimensions')
        with open(files[0],encoding='utf-8-sig',newline='') as h:
            events=[(int(z['userID']),int(z['itemID'])) for z in csv.DictReader(h,delimiter='\t') if int(z['x_label'])==0]
        verify(all(0<=j<len(keys) for _,j in events),'event index')
        items={j:i for i,(j,_) in enumerate(Counter(j for _,j in events).most_common(160))}
        users={j:i for i,(j,_) in enumerate(Counter(a for a,j in events if j in items).most_common(64))}
        x=np.zeros((len(users),len(items)))
        for a,b in events:
            if a in users and b in items:x[users[a],items[b]]=1
        vis=image[list(items)];txt=text[list(items)]
        verify(np.isfinite(vis).all() and np.isfinite(txt).all() and vis.any() and txt.any(),'nonfinite features')
        return dict(nrows=np.array(len(events)),mask=x,R=x,images=vis,language=txt)
    raise KeyError(p)
