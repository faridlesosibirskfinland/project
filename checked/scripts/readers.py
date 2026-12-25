import collections as col
import csv, io, itertools, json, math, gzip, re, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

def need(ok, what):
    if not ok:
        raise ValueError(what)

def table(z, name, enc='utf-8-sig', delim=','):
    with z.open(name) as b, io.TextIOWrapper(b, encoding=enc, newline='') as f:
        yield from csv.reader(f, delimiter=delim)

def retail(z):
    with zipfile.ZipFile(io.BytesIO(z.read('online_retail_II.xlsx'))) as book:
        ss=[''.join(x.itertext()) for x in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        need(all('xl/worksheets/sheet%d.xml'%i in book.namelist() for i in [1,2]),'sheets')
        for _,el in ET.iterparse(book.open('xl/worksheets/sheet1.xml')):
            if not el.tag.endswith('}row'): continue
            row={}
            for c in el:
                if len(c) and c[0].text:
                    v=c[0].text
                    row[c.attrib['r'][0]]=ss[int(v)] if c.attrib.get('t')=='s' else v
            if el.attrib['r']=='1':
                need([row[k] for k in 'ABDEFG']==['Invoice','StockCode','Quantity','InvoiceDate','Price','Customer ID'],'retail columns')
            elif all(k in row for k in 'ABDEFG') and row['A'].isdigit() and float(row['D'])>0 and float(row['F'])>0:
                yield row['G'],row['B'],1.,float(row['E']),row['A']
            el.clear()

def movies(p,z,tag):
    if p=='ML1':
        for s in z.open('ml-1m/movies.dat'):
            k,_,genre=s.decode('latin1').strip().split('::')
            tag[k]=genre.split('|')[0]
        for s in z.open('ml-1m/ratings.dat'):
            u,i,r,t=s.decode().strip().split('::')
            yield u,i,float(r),int(t),''
    if p=='ML20':
        for i,s in enumerate(table(z,'ml-20m/movies.csv')):
            if i and s[2]!='(no genres listed)': tag[s[0]]=s[2].split('|')[0]
        it=table(z,'ml-20m/ratings.csv')
        need(next(it)==['userId','movieId','rating','timestamp'],'ML20 columns')
        for u,i,r,t in it: yield u,i,float(r),int(t),''
    if p=='ML100':
        for s in z.open('ml-100k/u.item'):
            vs=s.decode('latin1').strip().split('|')
            if '1' in vs[6:]:tag[vs[0]]=str(vs[6:].index('1'))
        for u,i,r,t in table(z,'ml-100k/u.data',delim='\t'):yield u,i,float(r),int(t),''

def interactions(p,files,tag,extra):
    if p in ('AB','AS','AT'):
        with gzip.open(files[1],'rb') as g:
            need(b"'asin'" in g.readline(),'missing metadata ID')
        with files[0].open(encoding='utf-8') as f:
            for u,i,r,t in csv.reader(f):yield u,i,float(r),int(t),''
        return
    if p=='AZ':
        with gzip.open(files[1],'rt',encoding='utf-8') as g:
            need('parent_asin' in json.loads(g.readline()),'metadata')
        with gzip.open(files[0],'rt',encoding='utf-8') as g:
            for s in g:
                a=json.loads(s)
                yield a['user_id'],a['parent_asin'],float(a['rating']),int(a['timestamp']),''
        return
    if p=='KS':
        import tarfile
        with tarfile.open(files[0],mode='r|gz') as archive:
            for ent in archive:
                if ent.name!='KuaiRand-Pure/data/log_standard_4_08_to_4_21_pure.csv':continue
                need(ent.isfile(),'KS file')
                stream=archive.extractfile(ent)
                lines=(line.decode('utf-8-sig') for line in stream)
                for s in csv.DictReader(lines):
                    need(s['is_click'] in ('0','1'),'click')
                    yield s['user_id'],s['video_id'],float(s['is_click']),int(s['time_ms']),''
                return
        return
    if p=='GO':
        with gzip.open(files[0],'rt') as g:
            for s in g:
                u,t,lat,lon,i=s.strip().split('\t')
                need(abs(float(lat))<=90 and abs(float(lon))<=180,'GPS')
                yield u,i,1.,t,''
        return
    with zipfile.ZipFile(files[0]) as z:
        if p.startswith('ML'): yield from movies(p,z,tag)
        elif p=='OR': yield from retail(z)
        elif p=='UR':
            it=table(z,'rating_final.csv')
            need(next(it)[:3]==['userID','placeID','rating'] and 'userprofile.csv' in z.namelist(),'UR schema')
            for u,i,r,*other in it:yield u,i,float(r),0,''
        elif p=='LF':
            it=table(z,'user_artists.dat',delim='\t')
            need(next(it)==['userID','artistID','weight'],'LF schema')
            for u,i,r in it:yield u,i,float(r),0,''
        elif p in ['KA','KL','KY']:
            domain={'KA':'amazon-book','KL':'last-fm','KY':'yelp2018'}[p]
            base=next(s[:-len('train.txt')] for s in z.namelist() if s.endswith('/'+domain+'/train.txt'))
            name=base+'kg_final.txt'
            if name in z.namelist():first=z.open(name).readline()
            else:
                kg=zipfile.ZipFile(io.BytesIO(z.read(name+'.zip')))
                need(kg.testzip() is None,'KG inner CRC')
                first=kg.open(next(n for n in kg.namelist() if n.endswith('kg_final.txt'))).readline()
            need(len(first.split())==3 and base+'item_list.txt' in z.namelist(),'kg files')
            for s in z.open(base+'train.txt'):
                u,*items=s.decode().split()
                for i in items:yield u,i,1.,0,''
        elif p=='TM':
            for n in ['click','buy','cart','collect']:
                need(len(z.open('MBGCN-main/Tmall/'+n+'.txt').readline().split())==2,'TM schema')
            for s in z.open('MBGCN-main/Tmall/train.txt'):
                u,i=s.decode().split()
                yield u,i,1.,0,''
        elif p=='WE':
            base='GroupIM-master/data/weeplaces/'
            need(next(table(z,base+'group_users.csv'))==['group','user'],'membership')
            it=table(z,base+'train_gi.csv')
            need(next(it)==['group','item'],'groups')
            for u,i in it:yield u,i,1.,0,''
        elif p=='TF':
            it=table(z,'ta_feng_all_months_merged.csv')
            hdr=next(it)
            need(hdr[5]=='PRODUCT_ID' and hdr[1]=='CUSTOMER_ID','TF columns')
            for s in it:
                if float(s[6])>0:
                    m,d,y=s[0].split('/')
                    day=int(y)*10000+int(m)*100+int(d)
                    yield s[1],s[5],1.,day,s[0]
        elif p in ['NY','TK']:
            it=table(z,'dataset_TSMC2014_'+('NYC' if p=='NY' else 'TKY')+'.csv','latin1')
            need(next(it)[:2]==['userId','venueId'],'city')
            for s in it:
                need(abs(float(s[4]))<=90 and abs(float(s[5]))<=180,'coords')
                yield s[0],s[1],1.,s[-1],''
        elif p=='DG':
            for u,ss,i,t in table(z,'diginetica/v2/train.csv'):
                yield u+'_'+ss,i,1.,int(t),''
        elif p=='YC':
            for s in z.open('yoochoose-clicks.dat'):
                u,t,i,cat=s.decode().strip().split(',')
                yield u,i,1.,t,''
        elif p in ('DP','TR','YM','OT'):
            domain={'DP':'depaulmovie','TR':'tripadvisor','YM':'yahoo13','OT':'opentable'}[p]
            it=table(z,next(n for n in z.namelist() if n.endswith('/'+domain+'.inter')))
            hdr=next(it)
            need(hdr[:3]==['user_id:token','item_id:token','rating:float'] and len(hdr)>=5,'rating columns')
            for s in it:
                need(len(s)==len(hdr),'columns')
                yield s[0],s[1],float(s[2]),0,''
        elif p=='CO':
            with z.open('coat/train.ascii') as r,z.open('coat/propensities.ascii') as w:
                for u,(line,wp) in enumerate(zip(r,w)):
                    ratings=line.split();prop=wp.split()
                    need(len(ratings)==len(prop)==300,'propensity columns')
                    for j,v in enumerate(ratings):
                        if int(v):
                            need(0<float(prop[j])<=1,'propensity')
                            extra[str(u),str(j)]=float(prop[j])
                            yield str(u),str(j),float(v),0,''
        elif p=='RD':
            if 'website-data/redial_dataset.zip' in z.namelist():
                z=zipfile.ZipFile(io.BytesIO(z.read('website-data/redial_dataset.zip')))
            need('movies_with_mentions.csv' in z.namelist(),'ReDial movies')
            for raw in z.open('train_data.jsonl'):
                a=json.loads(raw)
                need('respondentWorkerId' in a and 'messages' in a,'dialogue fields')
                for i in a['movieMentions']:yield str(a['conversationId']),i,1.,0,''
        elif p=='OB':
            it=table(z,'open_bandit_dataset/random/men/men.csv')
            cols=next(it)
            need(cols[1:6]==['timestamp','item_id','position','click','propensity_score'],'OB columns')
            for s in it:
                if s[3]=='1':
                    need(0<float(s[5])<=1 and int(s[4]) in (0,1),'OB values')
                    yield s[1],s[2],float(s[4]),0,s[5]
        else: raise ValueError('unsupported profile')

def read(p,files):
    tag={};extra={}
    data=list(itertools.islice(interactions(p,files,tag,extra),45000))
    need(len(data)>30 and all(u and i and math.isfinite(r) for u,i,r,t,b in data),'empty or invalid input')
    return data,tag,extra
