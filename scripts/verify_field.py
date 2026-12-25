"""Offline audit of the submitted MAG run. Standard library only, no model execution."""
from collections import Counter
import csv
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import traceback
import uuid
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
KIT = 'MAG_PROGRAMMER_CHECKED.zip'
RUN = 'mag_checked_20261225_022143_46a32eff.zip'
HASH = {KIT:'39754fd65841548b91635753dac45225a77db2bcd86d222794351d3428544ce5',
        RUN:'4b6a8f9386b86e46e0f8ef3578a41dae0121b513020a56aee17029f80f7f93be'}

def sha(b):
    return hashlib.sha256(b).hexdigest()

def check(cond, error):
    if not cond:
        raise ValueError(error)

def archive(name):
    file=ROOT/'evidence'/name
    check(sha(file.read_bytes())==HASH[name], 'unexpected package '+name)
    with ZipFile(file) as z:
        check(z.testzip() is None and len(z.namelist())==len(set(z.namelist())), 'ZIP structure '+name)
        return {k:z.read(k) for k in z.namelist()}

def index(rows, columns=('task','profile','method')):
    records={}
    for rec in rows:
        key=tuple(rec[x] for x in columns)
        check(key not in records, 'duplicate '+str(key))
        records[key]=rec
    return records

def lines(b):
    return [json.loads(l) for l in b.splitlines()]

def table(b):
    return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))

def csvbytes(rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode('utf-8-sig')

def audit(emit):
    kit=archive(KIT)
    run=archive(RUN)
    manifest=kit['SHA256SUMS'].decode().splitlines()
    check(len(manifest)==266 and {l[66:]:l[:64] for l in manifest}==
          {k:sha(v) for k,v in kit.items() if k!='SHA256SUMS'},'checked package manifest')
    for k,b in kit.items():
        if k.startswith('checked/') or k=='__main__.py':
            path=ROOT/('evidence/checked_main.py' if k=='__main__.py' else k)
            check(path.read_bytes()==b,'different executable '+k)
    code=sha(b''.join(kit[k] for k in sorted(kit) if k.startswith('checked/scripts/') and k.endswith('.py')))
    log_name=RUN[:-4]+'.log'
    check(set(run)=={log_name,'arrays.json','cells.json','cells.jsonl','control.json','units.jsonl','example.jsonl','methods.json'},'field files')
    log=run[log_name].decode()
    check('PACKAGE_SHA256 '+HASH[KIT]+' ' in log and 'VERIFIED 266 REFERENCE owner '+sha(kit['review/rounds/candidate_02.jsonl']) in log,'package or reference log')
    check(log.rstrip().endswith('STATUS=REGRESSION_OK EXIT=0 SCIENCE=NOT_EVALUATED INIT=INCOMPLETE'),'final status')
    stages=re.findall(r'^TASK=(\w+) END=\S+ EXIT=(\d+)',log,re.M)
    check(stages==[(n,'0') for n in ('env_probe','test_all','checks','contracts','extra_ctr','arrays','replay')],'stages')
    times=[datetime.fromisoformat(x) for x in re.findall(r'^(?:TASK=MAG_CHECKED START=|END=)(\S+)',log,re.M)]
    check(len(times)==2 and times[1]>=times[0],'clock')
    tests=re.findall(r'^(test_\w+) \(([^)]+)\) \.\.\. ok$',log,re.M)
    controls=json.loads(run['control.json'])
    check(len(set(tests))==37 and 'Ran 37 tests' in log,'test suite')
    check(controls==json.loads(kit['audit/control.json'])==re.findall(r'^CONTROL_PASS (\S+)$',log,re.M) and len(set(controls))==16,'controls')
    emit('HASHES OK','RUN='+HASH[RUN],'KIT='+HASH[KIT],'CODE='+code)
    emit('STAGES',len(stages),'TESTS',len(tests),'CONTROLS',len(controls),'SECONDS',int((times[1]-times[0]).total_seconds()))
    arr=json.loads(run['arrays.json'])
    check(arr['profiles']==json.loads(kit['audit/npz_arrays.json']) and not arr['missing'] and not arr['different'],'array signatures')
    profiles=arr['profiles']
    arrays=sum(map(len,profiles.values()))
    check((len(profiles),arrays)==(34,354),'array count')
    emit('ARRAYS',arrays,'PROFILES',len(profiles))
    plan=index(table(kit['baseline/results/cells_538.csv']))
    pending=index(table(kit['reports/pending_cells.csv']))
    priority=index(table(kit['reports/priority_cells.csv']))
    field=index(lines(run['cells.jsonl']))
    owner=index(lines(kit['review/rounds/candidate_02.jsonl']))
    review=index(lines(kit['audit/checked_cells.jsonl']))
    check(len(plan)==538 and len(field)==491 and set(field)==set(owner)==set(review)=={k for k,r in plan.items() if r['state']!='SOURCE_UNCONFIRMED'},'cell keys')
    check(set(p[1] for p in field)==set(profiles),'profile mapping')
    sample={r['profile']:r for r in table(kit['audit/samples.csv'])}
    trace_count=steps=0
    success=set()
    blocked=set()
    delta=[]
    for k,r in field.items():
        o=owner[k]
        other=review[k]
        check(r['code']==other['code']==code and r['sample']==o['sample']==sample[k[1]]['owner']==plan[k]['sample_sha256'],'hash '+str(k))
        check(other['sample']==sample[k[1]]['review'],'review input')
        check(r['diff']==[] and all(r.get(key)==o.get(key) for key in ('status','queries','dimensions','distinct','scores','output','error')),'owner values '+str(k))
        check(other['status']==r['status'] and other.get('dimensions')==r.get('dimensions') and other.get('queries')==r.get('queries'),'shape or status '+str(k))
        if r['status']=='BLOCKED':
            check(plan[k]['state']=='BLOCKED' and r.get('error')==other.get('error') and r.get('error'),'missing reason')
            blocked.add(k)
            continue
        check(r['status']=='CANDIDATE_IO' and plan[k]['state']=='IO_OK','unexpected status')
        check(all(re.fullmatch('[0-9a-f]{64}',r[f]) for f in ('scores','output')) and r['queries']>0,'output declaration')
        success.add(k)
        if 'updates' in r:
            trace_count+=1
            upd=r['updates']
            check([x[0] for x in upd]==([] if k[2] in ('SwitchHybrid','CF+CBF') else [1,2]),'step numbers')
            check(all(math.isfinite(v) and v>0 for _,v in upd),'nonpositive adjustment')
            steps+=len(upd)
        delta.append(dict(task=k[0],profile=k[1],method=k[2],group=plan[k]['group'],owner_round02_match=1,
            between_env_scores_match=int(r['scores']==other['scores']),between_env_output_match=int(r['output']==other['output']),
            owner_output=r['output'],review_output=other['output'],owner_scores=r['scores'],review_scores=other['scores']))
    check((len(success),len(blocked),trace_count,steps)==(486,5,92,166),'totals')
    summary=dict(CANDIDATE_IO=len(success),same_scores=len(success),same_output=len(success),traced=trace_count,
                 updates=steps,BLOCKED=len(blocked),outside_reference=len(plan)-len(field))
    check(summary==json.loads(run['cells.json'])==json.loads(re.search('^COMPARE (.*)$',log,re.M)[1]),'run totals')
    check(set(pending)==set(plan)-success and not success.intersection(pending),'outstanding')
    emit('OWNER_REFERENCE',summary)
    def probes(fn,otherfn,cols,state,total):
        probes=index(lines(run[fn]),cols)
        ref=index(lines(kit[otherfn]),cols)
        check(len(probes)==total and probes.keys()==ref.keys(),'probe keys '+fn)
        for k,r in probes.items():
            check(r['status']==state and r['queries']>0 and all(re.fullmatch('[0-9a-f]{64}',r[s]) for s in ('scores','output')),'probe '+str(k))
        return {r['method'] for r in probes.values()}
    units=probes('units.jsonl','audit/units_after.jsonl',('task','method'),'UNIT_ONLY',51)
    examples=probes('example.jsonl','audit/example.jsonl',('method',),'EXAMPLE_ONLY',9)
    real={k[2] for k in success}
    methods={k[2] for k in plan}
    partial={k[2] for k in pending}&real
    fresh=methods-real
    check(len(methods)==122 and {k for k in pending if k[2] in fresh}==set(priority),'priority matrix')
    method_summary=dict(real=sorted(real),example_only=sorted(examples-real),unit_only=sorted(units-real-examples),missing=sorted(methods-real-examples-units))
    check(method_summary==json.loads(run['methods.json']) and not method_summary['missing'],'method inventory')
    emit('TESTED_REAL',len(real),'ALL',len(real-partial),'PARTIAL',len(partial),'EXAMPLE_ONLY',len(examples-real),'UNIT_ONLY',len(units-real-examples),'PRIORITY',len(priority))
    diff=[r for r in delta if not r['between_env_output_match']]
    hashes=[r for r in delta if not r['between_env_scores_match']]
    check(not ({(r['task'],r['profile'],r['method']) for r in diff} & set(pending)),'overlap')
    sizes=Counter(r['method'] for r in diff)
    split=Counter(r['task'][0] for r in diff)
    emit('CROSS_ENV',len(diff),'DIFFERENT_OUTPUTS',dict(split),'DIFFERENT_SCORES',len(hashes),'PROFILES',len({r['profile'] for r in diff}))
    emit('METHODS_WITH_DIFFERENCES',dict(sizes.most_common()))
    stats=dict(coverage=summary,methods={k:len(v) for k,v in method_summary.items()},methods_all=len(real-partial),methods_partial=len(partial),
        profiles_with_success=len({k[1] for k in success}),array_signatures=arrays,profile_signatures=len(profiles),
        priority_cells=len(priority),outstanding=len(pending),cross_environment=dict(outputs_equal=len(delta)-len(diff),scores_equal=len(delta)-len(hashes),
        different_by_task_family=dict(split),different_by_method=dict(sizes.most_common()),different_profiles=len({r['profile'] for r in diff}),
        containers_with_different_hash=sum(r['owner']!=r['review'] for r in sample.values())),
        seconds=int((times[1]-times[0]).total_seconds()),mode='ENGINEERING_ONLY',init='INCOMPLETE',acceptance='NOT_RECORDED')
    return {'verification.json':(json.dumps(stats,ensure_ascii=False,indent=2)+'\n').encode(),
            'results_486.csv':csvbytes(delta),'outputs_different_52.csv':csvbytes(diff),'laptop.log':run[log_name]}

def main():
    path=ROOT/'logs'
    path.mkdir(exist_ok=True)
    file=path/('verify_field_'+datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]+'.log')
    now=lambda:datetime.now().astimezone().isoformat(timespec='seconds')
    rc=1
    with file.open('x',encoding='utf-8') as fp:
        def emit(*values):
            print(*values,flush=True)
            print(*values,file=fp,flush=True)
        emit('TASK=MAG_FIELD_EVIDENCE START='+now(),'LOG='+file.relative_to(ROOT).as_posix())
        try:
            expected=audit(emit)
            for name,b in expected.items():
                check((ROOT/'field'/name).read_bytes()==b,'report mismatch '+name)
            rc=0
        except Exception:
            emit(traceback.format_exc().replace(str(ROOT)+'/',''))
        finally:
            emit('END='+now(),'STATUS='+('EVIDENCE_OK' if rc==0 else 'FAILED'),'EXIT='+str(rc),'SCIENCE=NOT_EVALUATED INIT=INCOMPLETE')
    return rc

if __name__=='__main__':
    sys.exit(main())
