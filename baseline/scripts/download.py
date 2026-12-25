"""Local cache first. Fetch only fixed public sources with a pinned digest."""
from pathlib import Path
import urllib.request,urllib.parse,ssl,html.parser,os,uuid,sys,json,zipfile,hashlib,time,shutil

def check(ok,reason):
    if not ok:raise ValueError(reason)
def sha(f):
    h=hashlib.sha256()
    for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    return h.hexdigest()
class Form(html.parser.HTMLParser):
    def __init__(self):super().__init__();self.fields={}
    def handle_starttag(self,tag,attrs):
        args=dict(attrs)
        if tag=='input' and args.get('name') in ['id','export','confirm','uuid']:
            self.fields[args['name']]=args.get('value','')
class Secure(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        check(newurl.startswith('https://'),'non TLS redirect')
        return super().redirect_request(req,fp,code,msg,headers,newurl)

def transfer(meta,dest):
    link=meta['url']
    check(link.startswith('https://'),'TLS required')
    check(shutil.disk_usage(dest.parent).free>meta['size']+250*1024**2,'space')
    opener=urllib.request.build_opener(Secure())
    for i in range(2):
        with opener.open(urllib.request.Request(link,headers={'User-Agent':'MAG dataset reader/1.0'}),timeout=45) as r:
            if 'html' in r.headers.get('Content-Type','').lower():
                check(not i and link.startswith('https://drive.usercontent.google.com/download?') and dest.name.split('.')[1]=='image','unexpected page')
                form=Form();body=r.read(48000).decode('utf-8','replace');form.feed(body)
                check('image_feat.npy' in body and form.fields.get('id')==urllib.parse.parse_qs(urllib.parse.urlsplit(link).query)['id'][0] and 'confirm' in form.fields,'unexpected Drive page')
                link='https://drive.usercontent.google.com/download?'+urllib.parse.urlencode(form.fields)
                continue
            h=hashlib.sha256();size=0
            with dest.open('xb') as f:
                for chunk in iter(lambda:r.read(2**20),b''):
                    size+=len(chunk);check(size<=meta['size'],'oversize')
                    h.update(chunk);f.write(chunk)
            check(size==meta['size'] and h.hexdigest()==meta['sha'],'digest or size')
            return
    raise ValueError('incomplete source')
def resolve(name,db,cache,local,offline):
    meta=db['files'][name]
    record=dict(file=name,bytes=meta['size'],sha256=meta['sha'])
    for parent in (cache,local):
        p=parent/name
        if p.is_file() and not p.is_symlink() and p.stat().st_size==meta['size']:
            with p.open('rb') as f:
                if sha(f)==meta['sha']:return dict(record,path=str(p.resolve()),state='HASH_MATCH')
    if name in db['repack']:
        for p in cache.glob('open_'+name[:-4]+'_*.zip'):
            if p.is_symlink() or p.stat().st_size>500*1024**2:continue
            try:
                expected=db['repack'][name]
                with zipfile.ZipFile(p) as z:
                    if sorted(z.namelist())!=sorted(expected):continue
                    for k,v in expected.items():
                        with z.open(k) as f:check(z.getinfo(k).file_size==v['size'] and sha(f)==v['sha'],'member')
                return dict(record,path=str(p.resolve()),state='MEMBERS_MATCH')
            except Exception:continue
    if offline:return dict(record,state='NO_CACHE')
    p=local/name
    if os.path.lexists(p):return dict(record,state='CONFLICT_LOCAL')
    tmp=local/(name+'.'+uuid.uuid4().hex+'.part')
    try:
        transfer(meta,tmp)
        os.link(tmp,p)
        return dict(record,path=str(p.resolve()),state='FETCHED_VERIFIED')
    except Exception as e:
        return dict(record,state='FETCH_FAILED',reason=type(e).__name__+' '+str(e)[:80].split('?')[0])
    finally:
        if tmp.is_file():tmp.unlink()

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    db=json.loads((root/'inputs.json').read_text())
    name,cache,local,out,offline=sys.argv[1:]
    result=resolve(name,db,Path(cache),Path(local),offline=='1')
    Path(out).write_text(json.dumps(result))
    print(name,result['state'],result.get('reason',''),flush=True)
