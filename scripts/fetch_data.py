"""Fixed release files. No user passwords, credentials, terms acceptance or archives unpacked."""
import gzip
import hashlib
from html.parser import HTMLParser
import os
from pathlib import Path
import shutil
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile

CHUNK=1024**2
DRIVE='https://drive.usercontent.google.com/download?'

# The mirror serves the same CSV bytes, but a different, pinned gzip encoding.
SNAP='https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/'
UCSD='https://mcauleylab.ucsd.edu/public_datasets/data/amazon/categoryFiles/'
RATINGS={'ratings_Beauty.csv','ratings_Sports_and_Outdoors.csv','ratings_Toys_and_Games.csv'}
# Keyed by the original SHA-256. Each record pins the alternate file AND its exact payload.
GZIP_PINS={
    'c7977dc0e0ead14ac7df8c1c6de74da00e4bebfad87a0f0c5763d4c5bc9b53a0':(
        97828609,'de77f42de70131ef35cb8e3274d4a290e511203c2cd0396b6440d541da055095',
        327703085,'28ce7a73a7e451c55ac7a59e19f991f7457e1af013d4bf564092976e07247a79'),
    'beffb81f3632050b28d8b0acb1ee27f0ddc2142e9a6abba293357a5312f5e876':(
        142851094,'f2e7039fa34b2242106dc78a1c8ed73b45326a58243af811c4ea9fd62581ae02',
        470588058,'1cde3e5e9a35c0f839c12735ffe07e26713b2ecb15651efd570f1b379349c920'),
    '677108a0fe0f47cce08885a348879a5a89dd69e75fbc5d66410ae436750df086':(
        180495263,'b9c941f7a5bf3632b7fed847549877995f4ee7eb7282602317dced3206eb5405',
        678042658,'758e8c2ce6ab7b1c3f3320825d82796e14366a2c4425ab74d40e12b739732f97')
}

GO_PRIMARY='https://snap.stanford.edu/data/loc-gowalla_totalCheckins.txt.gz'
GO_MIRROR=('https://huggingface.co/datasets/habedi/gowalla-dataset/resolve/'
           '99b1b557d6c3bb083480f646ece919045c27788d/original_data/loc-gowalla_totalCheckins.txt.gz')

def alternate(meta):
    url=meta.get('url','')
    if url==GO_PRIMARY and meta.get('sha')=='c1c3e19effba649b6c89aeab3c1f9459fad88cfdc2b460fc70fd54e295d83ea0':
        return dict(meta,url=GO_MIRROR)
    if not url.startswith(SNAP):return None
    filename=url[len(SNAP):]
    if filename in RATINGS:return dict(meta,url=UCSD+filename)
    pin=GZIP_PINS.get(meta['sha'])
    if pin and filename in {'meta_'+n[8:-4]+'.json.gz' for n in RATINGS}:
        return dict(url=UCSD+filename,size=pin[0],sha=pin[1],payload_size=pin[2],payload_sha=pin[3])
    return None

class Suspended(Exception):
    """Stop/pause requested. Always propagate to the scheduler without retries."""

class Invalid(Exception):
    pass

def require(test,reason):
    if not test: raise Invalid(reason)

def filehash(f):
    h=hashlib.sha256()
    for block in iter(lambda:f.read(CHUNK),b''):
        h.update(block)
    return h.hexdigest()

def verified(file,meta,members=None):
    if not file.is_file() or file.is_symlink():return None
    if file.stat().st_size==meta['size']:
        with file.open('rb') as f:
            if filehash(f)==meta['sha']:
                if 'payload_sha' not in meta:return 'SHA256'
                # Only decompress a byte-for-byte authenticated mirror file.
                with gzip.open(file,'rb') as raw:
                    if filehash(raw)==meta['payload_sha'] and raw.tell()==meta['payload_size']:
                        return 'GZIP_UCSD_SHA256'
                return None
    other=alternate(meta)
    if other and 'payload_sha' in other and file.stat().st_size==other['size']:
        return verified(file,other)
    if members and file.stat().st_size<500*CHUNK:
        try:
            with zipfile.ZipFile(file) as z:
                if sorted(z.namelist())!=sorted(members):return None
                for name,expect in members.items():
                    if z.getinfo(name).file_size!=expect['size']:return None
                    with z.open(name) as f:
                        if filehash(f)!=expect['sha']:return None
                return 'MEMBERS_SHA256'
        except (zipfile.BadZipFile,RuntimeError,ValueError,EOFError,OSError):
            pass
    return None

class Form(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields={}
    def handle_starttag(self,tag,attributes):
        fields=dict(attributes)
        if tag=='input' and fields.get('name') in ('confirm','id','uuid','export'):
            self.fields[fields['name']]=fields.get('value','')

class Secure(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        require(newurl.startswith('https://'),'NON_TLS_REDIRECT')
        return super().redirect_request(req,fp,code,msg,headers,newurl)

def connect(link,start,system):
    require(link.startswith('https://'),'HTTPS_REQUIRED')
    # A Conda installation can use an older CA store than the Linux system.
    if system:
        ctx=ssl.create_default_context(cafile='/etc/ssl/certs/ca-certificates.crt')
    else:
        ctx=ssl.create_default_context()
    opener=urllib.request.build_opener(Secure(),urllib.request.HTTPSHandler(context=ctx))
    headers={'User-Agent':'MAG dataset reader/1.0','Accept-Encoding':'identity'}
    if start:headers['Range']='bytes=%d-'%start
    return opener.open(urllib.request.Request(link,headers=headers),timeout=65)

def response(name,url,offset):
    system=False
    for _ in range(3):
        try:
            r=connect(url,offset,system)
        except urllib.error.URLError as e:
            if (not system and isinstance(e.reason,ssl.SSLCertVerificationError)
                and Path('/etc/ssl/certs/ca-certificates.crt').is_file()):
                system=True
                continue
            raise
        if 'html' not in r.headers.get('Content-Type','').lower():return r
        with r:
            text=r.read(65536).decode('utf-8','replace')
        require(name in ('MB.image','MS.image') and url.startswith(DRIVE) and 'image_feat.npy' in text,'HTML_NOT_DATA')
        form=Form()
        form.feed(text)
        ref=urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        require(form.fields.get('id')==ref['id'][0] and 'confirm' in form.fields,'DRIVE_FILE_UNCONFIRMED')
        url=DRIVE+urllib.parse.urlencode(form.fields)
    raise Invalid('DRIVE_CONFIRMATION_UNAVAILABLE')

def quarantine(path):
    if path.exists() and not path.is_symlink():
        path.rename(path.with_name(path.name+'.rejected_'+uuid.uuid4().hex[:8]))

def partial(parts,name,meta):
    # The two gzip encodings must never share offsets. CSV bytes are interchangeable.
    return parts/(name+('.ucsd.part' if 'payload_sha' in meta else '.part'))

def fetch(name,meta,cache,parts,progress):
    part=partial(parts,name,meta)
    final=cache/name
    require(not part.is_symlink() and (not part.exists() or part.is_file()),'INVALID_PART')
    size=meta['size']
    def publish():
        if not verified(part,meta):
            quarantine(part)
            raise Invalid('DIGEST_MISMATCH')
        require(not os.path.lexists(final),'TARGET_EXISTS')
        if os.name=='nt':
            os.rename(part,final)  # Windows refuses to replace an existing file.
        else:
            os.link(part,final)
            part.unlink()
        return final
    offset=part.stat().st_size if part.exists() else 0
    if offset==size:return publish()
    if offset>size:quarantine(part);offset=0
    require(shutil.disk_usage(cache).free>size-offset+128*CHUNK,'DISK_SPACE')
    if name=='CRIT.zip':
        import pinned_crit as pin
        require(meta['revision']==pin.REV and meta['sha']==pin.SHA,'PIN_MISMATCH')
        with response(name,pin.URL,0) as r:
            require(r.status==200,'UNEXPECTED_RESPONSE')
            payload=pin.normalize(r.read(10000001))
        with part.open('wb') as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        return publish()
    if progress:progress(name,offset,size)
    with response(name,meta['url'],offset) as r:
        if r.status==206:
            cr=r.headers.get('Content-Range','')
            require(cr==f'bytes {offset}-{size-1}/{size}','INVALID_RANGE')
        else:
            require(r.status==200,'UNEXPECTED_RESPONSE')
            offset=0
        length=r.headers.get('Content-Length')
        if length is not None:
            require(length==str(size-offset),'INVALID_RANGE' if offset else 'UNEXPECTED_SIZE')
        count=offset
        last=count
        with part.open('ab' if offset else 'wb') as f:
            while True:
                block=r.read(CHUNK)
                if not block:break
                count+=len(block)
                require(count<=size,'OVERSIZE')
                f.write(block)
                if progress and (count-last>=4*CHUNK or count==size):
                    progress(name,count,size)
                    last=count
            f.flush()
            os.fsync(f.fileno())
    require(count==size,'INCOMPLETE')
    return publish()

def why(e):
    if isinstance(e,urllib.error.HTTPError):return 'HTTP_'+str(e.code)
    if isinstance(e,urllib.error.URLError):
        return 'TLS_CERTIFICATE' if isinstance(e.reason,ssl.SSLCertVerificationError) else 'NETWORK_'+type(e.reason).__name__
    if isinstance(e,Invalid):return str(e)
    return type(e).__name__+('_'+str(e.errno) if getattr(e,'errno',None) else '')

def resolve(name,db,cache,local_dirs,online,progress):
    meta=db['files'][name]
    require(Path(name).name==name and name not in ('.','..'),'INVALID_NAME')
    members=db['repack'].get(name)
    for folder in dict.fromkeys([cache,*local_dirs]):
        paths=[folder/name]
        if members:paths+=sorted(folder.glob('open_'+name[:-4]+'_*.zip'))
        for p in paths:
            mode=verified(p,meta,members)
            if not mode:continue
            if folder!=cache:
                # A verified copy is independent of the original project.
                target=cache/p.name
                if os.path.lexists(target):continue
                work=cache/('.import_'+uuid.uuid4().hex)
                try:
                    shutil.copyfile(p,work)
                    require(verified(work,meta,members)==mode,'COPY_MISMATCH')
                    if os.name=='nt':os.rename(work,target)
                    else:os.link(work,target)
                finally:work.unlink(missing_ok=True)
                return target,'IMPORTED',mode
            return p,'CACHED',mode
    if os.path.lexists(cache/name):raise Invalid('CACHE_CONFLICT')
    if not online:raise Invalid('NO_LOCAL_FILE')
    parts=cache/'.partial'
    require(not parts.is_symlink(),'INVALID_PART_DIR')
    parts.mkdir(exist_ok=True)
    other=alternate(meta)
    routes=[meta]
    if other:
        routes.append(other)
        if 'payload_sha' in other and partial(parts,name,other).is_file():
            routes.reverse()
    attempts=4 if other else 3
    for attempt in range(attempts):
        route=routes[attempt%len(routes)]
        if other and progress:
            label='HUGGINGFACE' if route['url']==GO_MIRROR else 'UCSD'
            progress(name,'SOURCE',label if route is other else 'STANFORD')
        try:
            path=fetch(name,route,cache,parts,progress)
            scheme='GZIP_UCSD_SHA256' if 'payload_sha' in route else 'SHA256'
            return path,'DOWNLOADED',scheme
        except Suspended:
            raise
        except Exception as e:
            reason=why(e)
            if progress:progress(name,'RETRY_'+str(attempt+1),reason)
            if reason in ('HTTP_416','INVALID_RANGE'):
                quarantine(partial(parts,name,route))
            if reason in ('DISK_SPACE','INVALID_PART','TARGET_EXISTS','NON_TLS_REDIRECT'):
                raise
            if (attempt+1==attempts or
                (not other and reason in ('HTTP_401','HTTP_403','HTTP_404','HTML_NOT_DATA',
                    'OVERSIZE','INVALID_RANGE','DIGEST_MISMATCH','TLS_CERTIFICATE','UNEXPECTED_SIZE'))):
                raise
            time.sleep(2**attempt)
