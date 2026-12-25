"""Fixed release files. No user passwords, credentials, terms acceptance or archives unpacked."""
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
            if filehash(f)==meta['sha']:return 'SHA256'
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

def fetch(name,meta,cache,parts,progress):
    part=parts/(name+'.part')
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
    with response(name,meta['url'],offset) as r:
        if r.status==206:
            cr=r.headers.get('Content-Range','')
            require(cr.startswith('bytes %d-'%offset) and cr.endswith('/'+str(size)),'INVALID_RANGE')
        else:
            require(r.status==200,'UNEXPECTED_RESPONSE')
            offset=0
        count=offset
        last=count
        with part.open('ab' if offset else 'wb') as f:
            while True:
                block=r.read(CHUNK)
                if not block:break
                count+=len(block)
                require(count<=size,'OVERSIZE')
                f.write(block)
                if count-last>=32*CHUNK:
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
    for attempt in range(3):
        try:
            return fetch(name,meta,cache,parts,progress),'DOWNLOADED','SHA256'
        except Exception as e:
            reason=why(e)
            progress(name,'RETRY_'+str(attempt+1),reason)
            if reason=='HTTP_416':quarantine(parts/(name+'.part'))
            if attempt==2 or reason in ('HTTP_401','HTTP_403','HTTP_404','HTML_NOT_DATA','DISK_SPACE','OVERSIZE','INVALID_RANGE','DIGEST_MISMATCH','TLS_CERTIFICATE','INVALID_PART','TARGET_EXISTS'):
                raise
            time.sleep(2**attempt)
