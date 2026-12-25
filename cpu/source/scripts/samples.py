import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
"""Small engineering inputs. No evaluation split, no metrics, no dataset identifiers in exports."""
import ast, csv, gzip, io, itertools, json, zipfile, re, time, math, email.utils, datetime
from collections import defaultdict, Counter
import numpy as np
from readers import read, table, need
from pathlib import Path

def tokens(text):
    return re.findall(r'\w+',str(text).lower())[:64]

def encode(bags,maxcols=96):
    terms=Counter(t for bag in bags for t in set(bag))
    vocab={t:k for k,(t,_) in enumerate(sorted(terms.items(),key=lambda z:(-z[1],z[0]))[:maxcols])}
    a=np.zeros((len(bags),len(vocab)))
    for i,bag in enumerate(bags):
        for t in bag:
            if t in vocab:a[i,vocab[t]]+=1
    return a

def metadata(p,files,users,items):
    out={}
    if p.startswith('ML'):
        with zipfile.ZipFile(files[0]) as z:
            tags={}; demos={}
            if p=='ML1':
                for line in z.open('ml-1m/movies.dat'):
                    k,t,g=line.decode('latin1').strip().split('::')
                    tags[k]=(t,g.split('|'))
                for line in z.open('ml-1m/users.dat'):
                    u,sex,age,job,_=line.decode().strip().split('::')
                    demos[u]=[age,sex,'job'+job]
            if p=='ML20':
                for k,t,g in table(z,'ml-20m/movies.csv'):
                    tags[k]=(t,g.split('|'))
            if p=='ML100':
                for line in z.open('ml-100k/u.user'):
                    u,age,sex,job,_=line.decode('latin1').strip().split('|')
                    demos[u]=[str(int(age)//10),sex,job]
            if demos: out['U']=encode([demos[u] for u in users])
            if tags:
                out['V']=encode([tags[i][1] for i in items])
                out['text']=encode([tokens(tags[i][0])+tags[i][1] for i in items])
    if p in ['AB','AS','AZ','AT']:
        txt={};want=set(items)
        with gzip.open(files[1],'rt',encoding='utf-8') as stream:
            for n,line in enumerate(stream):
                if n>100000:break
                if p=='AZ':rec=json.loads(line);k=rec['parent_asin']
                else:
                    mark=re.search(r"""['"]asin['"]:\s*['"]([^'"]+)['"]""",line)
                    if not mark or mark[1] not in want:continue
                    rec=ast.literal_eval(line);k=rec['asin']
                if k in want:
                    txt[k]=tokens(str(rec.get('title',''))+' '+str(rec.get('categories','')))
                if len(txt)==len(want):break
        out['text']=encode([txt.get(i,[]) for i in items])
        out['V']=out['text']
    return out

def stamp(t):
    if not isinstance(t,str):return float(t)
    if t[:1].isdigit():
        return datetime.datetime.fromisoformat(t.replace('Z','+00:00')).replace(tzinfo=datetime.timezone.utc).timestamp()
    return email.utils.parsedate_to_datetime(t).timestamp()

def make(p,files):
    if p in ("MB","MS","EP"):
        import extended
        return extended.make(p,files)
    if p in ('CD','DC'):
        left=read('AB',files[:2])[0];right=read('AS',files[2:])[0]
        if p=='DC':left,right=right,left
        both={r[0] for r in left}&{r[0] for r in right}
        rows=[r for r in right if r[0] in both]
        tags={};extra={}
    else:rows,tags,extra=read(p,files)
    if p=='RD':
        with zipfile.ZipFile(files[0]) as z:
            if 'website-data/redial_dataset.zip' in z.namelist():
                z=zipfile.ZipFile(io.BytesIO(z.read('website-data/redial_dataset.zip')))
            rows=[]
            for line in itertools.islice(z.open('train_data.jsonl'),3500):
                r=json.loads(line)
                for j,msg in enumerate(r['messages']):
                    for i in re.findall(r'@(\d+)',msg['text']):
                        rows.append((str(r['conversationId']),i,1.,j,str(msg['senderWorkerId']==r['respondentWorkerId'])))
    if p=='KS':return dict(nrows=np.array(len(rows)))
    freq=Counter(r[1] for r in rows)
    # Catalogues are intentionally small. Protect stateful inputs from unordered set iteration.
    items=[k for k,_ in freq.most_common(160)]
    ii={x:j for j,x in enumerate(items)}
    raw=defaultdict(list)
    for u,i,v,t,b in rows:
        if i in ii:raw[u].append((stamp(t),ii[i],v,b))
    users=sorted(raw,key=lambda u:(-len(raw[u]),u))[:64]
    ui={u:i for i,u in enumerate(users)}
    n,m=len(users),len(items)
    need(n>=3 and m>=6,'small sample')
    r=np.zeros((n,m)); mask=np.zeros_like(r);counts=np.zeros_like(r)
    propensity=np.ones_like(r);last=np.zeros_like(r)
    seq=np.full((n,24),-1,dtype=int); clk=np.zeros_like(seq,dtype=float)
    orders=np.zeros((n,12,m));response=np.zeros_like(r)
    for k,u in enumerate(users):
        group=defaultdict(set)
        for t,i,v,b in sorted(raw[u],key=lambda x:x[0]):
            mask[k,i]=1;r[k,i]=v;counts[k,i]+=1;last[k,i]=t
            if (u,items[i]) in extra:propensity[k,i]=extra[u,items[i]]
            if p in ('TF','OR'):group[b].add(i)
            if p=='RD' and b=='True':response[k,i]=1
        tail=sorted(raw[u],key=lambda x:x[0])[-24:]
        seq[k,-len(tail):]=[e[1] for e in tail]
        clk[k,-len(tail):]=[e[0] for e in tail]
        for j,o in enumerate(list(group.values())[-12:][::-1]):
            orders[k,11-j,list(o)]=1
    data=dict(nrows=np.array(len(rows)),R=r,mask=mask,freq=counts,seq=seq,clock=clk,orders=orders,
              prop=propensity,last=last,response=response)
    data.update(metadata(p,files,users,items))
    if p in ('CD','DC'):
        origin=Counter(i for u,i,*_ in left if u in ui)
        index={x:k for k,(x,_) in enumerate(origin.most_common(160))}
        source=np.zeros((n,len(index)))
        for u,i,*_ in left:
            if u in ui and i in index:source[ui[u],index[i]]=1
        data['source']=source
    if p=='GO':
        points={}
        with gzip.open(files[0],'rt') as g:
            for row in itertools.islice(g,45000):
                u,t,a,b,i=row.strip().split('\t');points[i]=[float(a),float(b)]
        data['coords']=np.array([points[k] for k in items])
    if p in ('NY','TK','UR','KA','KL','KY','WE','TM','DP','TR','YM','OT','OB'):
        with zipfile.ZipFile(files[0]) as z:
            if p in ('NY','TK'):
                it=table(z,'dataset_TSMC2014_'+('NYC' if p=='NY' else 'TKY')+'.csv','latin1')
                next(it)
                points={v[1]:[float(v[4]),float(v[5])] for v in itertools.islice(it,45000)}
                data['coords']=np.array([points[k] for k in items])
            if p=='UR':
                def entities(key):
                    it=table(z,key+'.csv','latin1');header=next(it)
                    return {row[0]:dict(zip(header,row)) for row in it}
                cost={'low':1,'medium':2,'high':3};geo=entities('geoplaces2');people=entities('userprofile')
                data['cost']=np.array([cost.get(geo[i]['price'],0) for i in items])
                data['budget']=np.array([cost.get(people[u]['budget'],0) for u in users])
                data['coords']=np.array([[float(geo[i][k]) for k in ('latitude','longitude')] for i in items])
                data['origin']=np.array([[float(people[u][k]) for k in ('latitude','longitude')] for u in users])
            if p in ('DP','TR','YM','OT'):
                domain={'DP':'depaulmovie','TR':'tripadvisor','YM':'yahoo13','OT':'opentable'}[p]
                it=table(z,next(a for a in z.namelist() if a.endswith('/'+domain+'.inter')))
                next(it); pairs=[];side=[]
                for a in itertools.islice(it,45000):
                    if a[0] in ui and a[1] in ii:
                        pairs.append((ui[a[0]],ii[a[1]],float(a[2])))
                        if p in ('YM','OT'):side.append([float(x) for x in a[3:7]])
                        else:side.append([str(j)+'_'+x for j,x in enumerate(a[3:-1])])
                data['pairs']=np.array(pairs)
                data['side']=np.array(side) if p in ('YM','OT') else encode(side)
            if p=='OB':
                data['logged']=np.array([[ii[i],float(v),float(prob)] for u,i,v,t,prob in rows if i in ii])
                it=table(z,'open_bandit_dataset/random/men/item_context.csv')
                hdr=next(it)
                feats={row[hdr.index('item_id')]:row for row in it}
                data['itemctx']=encode([[str(j)+'_'+x for j,x in enumerate(feats[i]) if j>1] for i in items])
            if p=='WE':
                pref='GroupIM-master/data/weeplaces/'
                it=table(z,pref+'group_users.csv');next(it);members=defaultdict(set)
                for g,a in it:
                    if g in ui:members[g].add(str(int(float(a))))
                ids=sorted(set.union(*members.values()))
                who={a:i for i,a in enumerate(ids)}
                mat=np.zeros((len(ids),m));membership=np.zeros((n,len(ids)))
                for g,people in members.items():
                    for a in people:membership[ui[g],who[a]]=1
                it=table(z,pref+'train_ui.csv');next(it)
                for a,i in it:
                    if a in who and i in ii:mat[who[a],ii[i]]=1
                data.update(individual=mat,members=membership)
            if p=='TM':
                events=[]
                for what in ('click','cart','collect'):
                    a=np.zeros_like(r)
                    for line in z.open('MBGCN-main/Tmall/'+what+'.txt'):
                        u,i=line.decode().split()
                        if u in ui and i in ii:a[ui[u],ii[i]]=1
                    events.append(a)
                data['events']=np.array(events)
            if p in ('KA','KL','KY'):
                domain={'KA':'amazon-book','KL':'last-fm','KY':'yelp2018'}[p]
                name=next(k for k in z.namelist() if k.endswith('/'+domain+'/train.txt')).replace('train.txt','kg_final.txt')
                if name in z.namelist():stream=z.open(name)
                else:
                    inner=zipfile.ZipFile(io.BytesIO(z.read(name+'.zip')))
                    stream=inner.open(next(k for k in inner.namelist() if k.endswith('kg_final.txt')))
                facts=defaultdict(list)
                for line in itertools.islice(stream,3000000):
                    h,rel,tail=line.decode().split()
                    if h in ii and len(facts[h])<12:facts[h].append((rel,tail))
                data['kg']=np.array([(ii[i],int(rel),int(t)) for i,es in facts.items() for rel,t in es],dtype=int).reshape(-1,3)
    return data

if __name__=='__main__':
    import sys
    p=sys.argv[1]
    result=make(p,[Path(x) for x in sys.argv[3:]])
    np.savez_compressed(sys.argv[2],**result)
    print(p,int(result['nrows']),{k:v.shape for k,v in result.items() if k not in ('last','freq','response','clock','prop')})
