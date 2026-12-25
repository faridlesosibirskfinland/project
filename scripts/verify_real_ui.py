"""Maintainer integration test, only in a dedicated checkout with a populated real cache."""
from pathlib import Path
import collections, json, os, queue, subprocess, sys, tempfile, time, threading, zipfile, hashlib, csv, io
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
def require(test,reason):
    if not test:
        raise RuntimeError(reason)
def wait_for(predicate,timeout=60):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        state=server_state()
        if predicate(state):
            return state
        if state['run'] and state['run']['status']=='ERROR':
            raise RuntimeError(state['run']['reason'])
        time.sleep(.15)
    print('LAST',state.get('stage'),state.get('current'),state.get('run',{}),flush=True)
    raise RuntimeError('timeout')
def server_state():
    return page.request.get(url+'api/real').json()
def status(state):
    return state['run']['status'] if state['run'] else 'IDLE'
def passed(state):
    return {r['num']:r['ms'] for r in state['cells'] if r['status']=='OK'}
def snapshot(code):
    s=wait_for(lambda x:status(x)==code and not x['busy'],180)
    require(s['run']['id']==rid,'run id changed')
    print('STATUS',code,'OK',len(passed(s)),flush=True)
    return s
def start():
    global url,proc
    proc=subprocess.Popen([sys.executable,'-I','-X','utf8','-B','-u','scripts/start_mag.py','--no-browser','--watch-stdin'],
        cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
    q=queue.Queue()
    def listen(p):
        for line in p.stdout:
            if line.startswith('MAG_URL='):
                q.put(line.strip().split('=',1)[1])
            elif line.startswith(('END=','ERROR','FAILED_CALL','Traceback','RuntimeError','TASK=','LIBS','EXTRA_')) or 'Error:' in line:
                print(line.strip(),flush=True)
        q.put(None)
    threading.Thread(target=listen,args=(proc,),daemon=True).start()
    url=q.get(timeout=70)
    require(url,'no URL')
    page.goto(url)
    page.locator('#real').wait_for(state='visible')
    page.wait_for_function("document.getElementById('rPhase').textContent!=='Подключение'",timeout=15000)
def close(kill=False):
    if proc.poll() is None:
        if kill:
            proc.kill()
        else:
            proc.stdin.write('stop\n')
            proc.stdin.flush()
        rc=proc.wait(timeout=45)
        require(kill or rc==0,'server exit '+str(rc))
def click(btn):
    page.locator('#r'+btn).click(timeout=15000)
def resume():
    click('Resume')
    wait_for(lambda x:status(x)=='RUNNING')
def unique(s,old):
    cur=passed(s)
    require(all(cur.get(i)==v for i,v in old.items()),'changed step')
    require(all(c['tries']==1 for c in s['cells'] if c['status']=='OK'),'duplicate steps')
proc=None
require(len(sys.argv)==2 and sys.argv[1] in ('--test-checkout','--upgrade-before','--upgrade-after'),
        'Run only in an isolated test checkout')
upgrade=sys.argv[1].startswith('--upgrade-')
if upgrade:
    import shutil
    source=ROOT
    temp=tempfile.TemporaryDirectory(prefix='mag-review-',dir=source.parent)
    ROOT=Path(temp.name)/'checkout'
    subprocess.run(['git','clone','--quiet','-c','core.autocrlf=true','--no-checkout',str(source),str(ROOT)],check=True)
    subprocess.run(['git','switch','-q','-c','test-source','71ae98d6c09332564597103ac24c675a1b100864'],cwd=ROOT,check=True)
    for folder in ('samples','mag_verified_cache'):
        (ROOT/'data'/folder).mkdir(parents=True)
        for file in (source/'data'/folder).iterdir():
            if file.is_file() and not file.is_symlink() and not file.name.startswith('.'):
                os.link(file,ROOT/'data'/folder/file.name)
    print('OLD checkout 71ae98d, local cache only')
require((ROOT/'data/mag_verified_cache/OB.zip').exists(),'No real cache')
errors=[]
with sync_playwright() as pw:
    options={'executable_path':os.environ['MAG_CHROME']} if os.environ.get('MAG_CHROME') else {}
    browser=pw.chromium.launch(headless=True,**options)
    page=browser.new_page(viewport={'width':1420,'height':1000})
    page.on('pageerror',lambda e: errors.append(str(e)))
    page.on('dialog',lambda dialog:dialog.accept())
    try:
        start()
        require(len(server_state()['cells'])==557,'queue size')
        page.locator('[data-go="datasets"]').click()
        page.locator('#probeData').click()
        page.locator('#real').wait_for(state='visible')
        require(not page.locator('#rOnline').is_checked() or page.locator('#rOnline').is_enabled(),'invalid mode')
        if not os.environ.get('MAG_ONLINE_TEST'):
            page.locator('#rOnline').uncheck()
        else:
            require(page.locator('#rOnline').is_checked(),'download disabled by default')
        click('Start')
        s=wait_for(lambda x:status(x)=='RUNNING')
        rid=s['run']['id']
        if upgrade:
            if sys.argv[1]=='--upgrade-after':
                wait_for(lambda x:len(passed(x))>=4,180)
            click('Stop')
            first=snapshot('STOPPED')
            prior=passed(first)
            require(bool(prior)==(sys.argv[1]=='--upgrade-after'),'wrong old checkpoint')
            before_sig=first['run']['signature']
            print('BEFORE',rid,len(prior),flush=True)
            close()
            subprocess.run(['git','pull','-q','--ff-only','origin','main'],cwd=ROOT,check=True)
            # If supplied, use independently verified alternate encodings in this isolated clone.
            alt=os.environ.get('MAG_UCSD_TEST')
            if alt:
                for code in ('AB','AT','AS'):
                    for name in (code+'.csv',code+'_meta.gz'):
                        file=ROOT/'data/mag_verified_cache'/name
                        file.unlink()
                        os.link(Path(alt)/name,file)
                    (ROOT/'data/samples'/(code+'.npz')).unlink(missing_ok=True)
            start()
            old=snapshot('STOPPED')
            require(old['run']['signature']==before_sig,'opening migrated too early')
            require(rid in page.locator('#rHistory').inner_text(),'full id missing')
            require(page.locator('#rNetwork').is_visible(),'resume network options hidden')
            page.locator('#rOnline').uncheck()
            resume()
            after=wait_for(lambda x:len(passed(x))>=len(prior)+4,230)
            unique(after,prior)
            require(after['run']['id']==rid and len(after['history'])==1,'wrong migrated queue')
            require(not json.loads(after['run']['settings'])['online'],'resume settings')
            require(after['run']['signature']!=before_sig,'migration not recorded')
            print('PULL_RESUME',rid,len(passed(after)),'kept',len(prior),flush=True)
        wait_for(lambda x:len(passed(x))>=4,180)
        click('Pause')
        a=snapshot('PAUSED')
        resume()
        wait_for(lambda x:len(passed(x))>len(passed(a))+6,150)
        click('Stop')
        b=snapshot('STOPPED')
        unique(b,passed(a))
        close()
        start()
        snapshot('STOPPED')
        resume()
        before=wait_for(lambda x:len(passed(x))>len(passed(b))+7,150)
        close(kill=True)
        start()
        recovered=snapshot('INTERRUPTED')
        unique(recovered,passed(before))
        resume()
        wait_for(lambda x:status(x) in ('PARTIAL','DONE') and not x['busy'],550)
        s=server_state()
        unique(s,passed(recovered))
        require(s['run']['id']==rid,'wrong run')
        print('FINAL',status(s),collections.Counter(r['status'] for r in s['cells']))
        ok=[r for r in s['cells'] if r['status']=='OK']
        methods={r['method']:r['tier'] for r in ok}
        print('METHODS',len(methods),collections.Counter(methods.values()),'PROFILES',len({r['profile'] for r in ok}))
        print('SPLIT',collections.Counter(r['track'] for r in ok),'BLOCKED',collections.Counter(r['profile'] for r in s['cells'] if r['status']=='BLOCKED'))
        print('FAILED',[(r['profile'],r['method'],r['detail']) for r in s['cells'] if r['status']=='ERROR'][:8])
        page.reload()
        page.wait_for_function("document.getElementById('rStats').textContent.includes('122 / 122')",timeout=12000)
        with page.expect_download() as downloading:
            click('Export')
        path=downloading.value.path()
        with zipfile.ZipFile(path) as z:
            require(z.testzip() is None,'damaged zip')
            for name,count in [('matrix_v2',538),('supplementary',19),('methods',122),('cells',557)]:
                require(len(list(csv.DictReader(io.StringIO(z.read(name+'.csv').decode('utf-8-sig')))))==count,'bad '+name)
            require(len(json.loads(z.read('cells.json')))==557,'incomplete export')
            for n in ('report.html','coverage.svg','events.jsonl','sources.json'):
                require(len(z.read(n))>200,'missing report')
            if upgrade:
                items=[json.loads(line) for line in z.read('events.jsonl').splitlines()]
                migrations=[json.loads(e['detail']) for e in items if e['what']=='TRANSPORT_UPGRADE']
                require(len(migrations)==1 and migrations[0]['kept']==len(prior),'audit trail')
                require(migrations[0]['previous_signature']==before_sig,'previous signature')
                require(migrations[0]['signature']==s['run']['signature'],'new signature')
                if os.environ.get('MAG_UCSD_TEST'):
                    cells=json.loads(z.read('cells.json'))
                    for code in ('AB','AT','AS'):
                        require(any(c['profile']==code and c['status']=='OK' and
                                c['source_check'][code+'_meta.gz']=='GZIP_UCSD_SHA256' for c in cells),
                                'mirror data not consumed '+code)
                    print('THREE_MIRROR_PROFILES_OK')
            print('EXPORT',len(z.namelist()),'files','SHA256',hashlib.sha256(path.read_bytes()).hexdigest())
        if os.environ.get('MAG_PREVIEW'):
            page.screenshot(path=os.environ['MAG_PREVIEW'])
        require(len(methods)==122 and len(ok)>=505,'missing methods')
        require(not errors,'JS errors '+str(errors))
        print('PASS same series, committed results unchanged, one attempt per successful cell, no JS errors')
    finally:
        if proc:
            close()
        browser.close()
        if upgrade:
            require(not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT),
                    'tracked files changed')
            temp.cleanup()
