"""Additional engineering profiles. They never qualify a different V2 key."""
import csv
import gzip
import io
import itertools
import json
import re
import tarfile
import zipfile
from collections import Counter
import numpy as np
from boot import need
from adapters import index, matrix, news_arrays, pack_clicks
from samples import tokens

FILES = {
    'ebnerd_demo.zip':dict(size=21499083, sha='fb28b4f95249c6571f2fe52ed4083a810ba7da651aa38123d16b232bbeca72c2',
                           url='https://ebnerd-dataset.s3.eu-west-1.amazonaws.com/ebnerd_demo.zip'),
    'aotm2011_playlists.json.gz':dict(size=52200612,sha='bafd7329784201d874be6b4f440d832b243d011dc6f1d51f99a78b7465e4c83b',
                                     url='https://brianmcfee.net/data/aotm2011_playlists.json.gz')
}
EXTRA = {
    'RDG':('ReDial + MovieLens 20M · жанры и слова', ['RD.zip','ML20.zip'],'R19',['KBRD','KGSF']),
    'EB':('EB-NeRD demo · показы новостей', ['ebnerd_demo.zip'],'R20',['PastCTR','NRMS','NAML','LSTUR','LambdaMART']),
    'AOTM':('Art of the Mix 2011 · плейлисты', ['aotm2011_playlists.json.gz'],'R22',['PlaylistKNN','TrackCooccur']),
    'OBCTR':('Open Bandit · показы товаров', ['OB.zip'],'X05',['PriorCTR','LR','FFM','Wide&Deep','DeepFM','DCN-V2','AutoInt','LightGBM']),
    'KLOG':('KuaiRand · переходы из журнала', ['KS.gz'],'X08',['MyopicPolicy','DDPG'])
}

def bandit(path):
    with zipfile.ZipFile(path) as z, z.open('open_bandit_dataset/random/men/men.csv') as raw:
        reader=csv.DictReader(io.TextIOWrapper(raw,encoding='utf-8-sig'))
        keys=['click','item_id','position']+[k for k in reader.fieldnames if k.startswith(('user_feature_', 'user-item_affinity_'))]
        rows=[[r[k] for k in keys] for r in itertools.islice(reader,1024)]
    need(len(rows)==1024 and len(keys)>5,'BANDIT_FIELDS')
    return pack_clicks(rows)

def ebnerd(path):
    import pyarrow.parquet as pq
    with zipfile.ZipFile(path) as z:
        def read(name,keys):
            return pq.read_table(io.BytesIO(z.read(name+'.parquet')),columns=keys.split(),use_threads=False).to_pylist()
        news={r['article_id']:[str(r['category']),str(r['category_str'] or ''),r['title'] or '',r['subtitle'] or '']
              for r in read('articles','article_id title subtitle category category_str')}
        history={r['user_id']:sorted(zip(r['impression_time_fixed'],r['article_id_fixed']))
                 for r in read('train/history','user_id impression_time_fixed article_id_fixed')}
        records=[]
        for i,r in enumerate(read('train/behaviors','impression_time user_id article_ids_inview article_ids_clicked')):
            tm=r['impression_time']
            hist=[k for t,k in history.get(r['user_id'],[]) if t<tm and k in news][-16:]
            clicks=set(r['article_ids_clicked'] or ())
            shown=[(k,str(int(k in clicks))) for k in (r['article_ids_inview'] or ())]
            if shown:
                records.append((tm,i,hist,shown))
    return news_arrays(news,records)

def playlist(path):
    # Bound input to the first complete records. No song content is requested.
    with gzip.open(path) as src:
        text=src.read(8*1024**2).decode('utf8',errors='strict')
    parser=json.JSONDecoder()
    rows=[]
    pos=text.index('[')+1
    for u in range(1000):
        pos=re.compile(r'[\s,]*').match(text,pos).end()
        pl,pos=parser.raw_decode(text,pos)
        rows.extend((u,item[1],1.,j+1) for j,item in enumerate(pl['playlist']) if item[1])
    pool=index((r[1] for r in rows),160)
    return matrix([r for r in rows if r[1] in pool])[0]

def graph(dialogues, ratings, base):
    # Use the same ordering as samples.make('RD', ...). Match only unambiguous exact title/year keys.
    def key(name):
        return ' '.join(re.findall(r'\w+',name.casefold()))
    freq=Counter()
    titles={}
    with zipfile.ZipFile(dialogues) as z:
        if 'website-data/redial_dataset.zip' in z.namelist():
            z=zipfile.ZipFile(io.BytesIO(z.read('website-data/redial_dataset.zip')))
        for line in itertools.islice(z.open('train_data.jsonl'),3500):
            r=json.loads(line)
            titles.update(r['movieMentions'] or {})
            for msg in r['messages']:
                freq.update(re.findall(r'@(\d+)',msg['text']))
    movie=index(freq,160)
    need(len(movie)==base['mask'].shape[1],'ITEM_ALIGNMENT')
    genres={}
    with zipfile.ZipFile(ratings) as z, z.open('ml-20m/movies.csv') as h:
        for r in csv.DictReader(io.TextIOWrapper(h,encoding='utf8')):
            title=key(r['title'])
            genres[title]=[] if title in genres or r['genres']=='(no genres listed)' else r['genres'].split('|')
    words=[]
    edges=[]
    tags={}
    for mid,j in movie.items():
        name=titles.get(mid,'')
        categories=genres.get(key(name),[]) if re.search(r'\(\d{4}\)',name) else []
        for tag in categories:
            edges.append((j,0,tags.setdefault(tag,len(tags))))
        words.append(tokens(re.sub(r'\(\d{4}\)','',name)+' '+' '.join(categories)))
    need(len({r[0] for r in edges})>=10,'INSUFFICIENT_ALIGNMENT')
    vocab=index(itertools.chain.from_iterable(words),256)
    v=np.zeros((len(words),len(vocab)))
    for i,terms in enumerate(words):
        for k in terms:
            if k in vocab:
                v[i,vocab[k]]=1
    g=v.T@v
    np.fill_diagonal(g,0)
    need(g.any(),'EMPTY_GRAPH')
    return dict(base,kg=np.array(edges,int),item_words=v,word_graph=g)

def logged(path):
    # Offline transition smoke test, no simulated or counterfactual reward.
    with tarfile.open(path,'r|gz') as arc:
        item=next(it for it in arc if it.name=='KuaiRand-Pure/data/log_standard_4_08_to_4_21_pure.csv')
        it=csv.DictReader(line.decode('utf-8-sig') for line in arc.extractfile(item))
        events=sorted((int(r['time_ms']),r['user_id'],r['video_id'],int(r['is_click'])) for r in itertools.islice(it,80000))
    split=len(events)//3
    actions=index((r[2] for r in events[:split]),32)
    need(len(actions)>=5,'SHORT_CATALOGUE')
    seen=np.zeros(len(actions))
    hits=np.zeros_like(seen)
    users={}
    transitions=[]
    for tm,u,v,y in events:
        need(y in (0,1),'CLICK_RANGE')
        old,stamp=users.get(u,([],0))
        nxt=(old+[y])[-8:]
        if v in actions:
            j=actions[v]
            if tm>events[split][0] and len(old)==8 and tm>stamp:
                transitions.append((old,nxt,(hits+1)/(seen+2),j,y))
            hits[j]+=y
            seen[j]+=1
        users[u]=(nxt,tm)
        if len(transitions)>=256:
            break
    need(len(transitions)>=8,'SHORT_LOG')
    state,nxt,prior,j,y=zip(*transitions)
    act=np.eye(len(actions))[list(j)]
    return dict(state=np.array(state,float),nextstate=np.array(nxt,float),immediate=np.array(prior),
        action=act,mask=act,reward=np.array(y,float),simulator='LOGGED_KUAIRAND')

def prepare(profile,paths,base):
    if profile=='RDG':
        return graph(*paths,base)
    return {'KLOG':logged,'AOTM':playlist,'EB':ebnerd,'OBCTR':bandit}[profile](*paths)
