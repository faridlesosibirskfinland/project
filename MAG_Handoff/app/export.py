"""Generate one consistent, portable snapshot of a synthetic run."""
import csv
import hashlib
import io
import json
import random
import statistics
import tempfile
import zipfile
import zlib
import example
from summary import overview
from store import dumps, now, Rejected

def line(f,*items):
    s=io.StringIO()
    csv.writer(s).writerow(items)
    f.write(s.getvalue().encode())

def contrast(values):
    if len(values)<5:
        return ('','')
    rng=random.Random(274)
    means=sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(1000))
    return means[24],means[974]

def figure(agg,run):
    k=run['config']['k']
    text=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="660" viewBox="0 0 1200 660">',
          '<rect width="1200" height="660" fill="#ffffff"/><g font-family="DejaVu Sans, sans-serif" fill="#17243c">',
          f'<text x="54" y="58" font-weight="bold" font-size="29">Контрольная серия • nDCG@{k}</text>',
          f'<text x="54" y="96" font-size="18">Синтетические данные · {run["id"]} · {run["done"]} из {run["total"]} шагов · {run["state"]}</text>']
    for i,name in enumerate(example.SCENARIOS):
        text.append(f'<text x="{362+310*i}" y="154" text-anchor="middle" font-size="18">{name}</text>')
    for i,m in enumerate(example.METHODS):
        y=177+66*i
        text.append(f'<text x="54" y="{y+36}" font-size="19">{m}</text>')
        for j,g in enumerate(agg):
            vals=g[m]
            avg=statistics.mean(vals) if vals else None
            color="#eff2f8" if avg is None else "#2855e2"
            opacity=1 if avg is None else min(1,.08+avg*2)
            v='—' if avg is None else f'{avg:.4f}'
            fg='white' if avg is not None and opacity>.62 else '#142340'
            text.append(f'<rect x="{215+310*j}" y="{y}" width="296" height="58" rx="8" fill="{color}" opacity="{opacity}"/>')
            text.append(f'<text x="{362+310*j}" y="{y+36}" font-size="20" text-anchor="middle" fill="{fg}">{v}</text>')
    text.append('<text x="54" y="619" font-size="17">Число завершённых повторов по сценариям — '+
                ' / '.join(str(len(g[example.METHODS[0]])) for g in agg)+'. Прочерк означает отсутствие данных.</text></g></svg>')
    return ''.join(text)

def report(store,rid):
    out=tempfile.TemporaryFile()
    try:
        with store.tx(False) as db, zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            r=db.execute('SELECT * FROM runs WHERE id=?',(rid,)).fetchone()
            if not r: raise Rejected('Нет серии')
            run=dict(r);run['config']=json.loads(run['config'])
            if not run['done']: raise Rejected('Нет завершённых шагов')
            run['snapshot']=now()
            agg=[{m:[] for m in example.METHODS} for _ in example.SCENARIOS]
            measurements=[{m:[] for m in example.METHODS} for _ in example.SCENARIOS]
            pairs={}
            head=['step','scenario','seed','k']
            with z.open('per_query.csv','w') as f:
                line(f,*head,*example.RAW)
                for idx,summary,raw,sha in db.execute('SELECT idx,summary,raw,sha FROM batches WHERE run=? ORDER BY idx',(rid,)):
                    if hashlib.sha256(summary.encode()+raw).hexdigest()!=sha:
                        raise Rejected('Ошибка проверки контрольной суммы')
                    info=json.loads(summary)
                    for m,u,targets,ids,*scores in json.loads(zlib.decompress(raw)):
                        line(f,idx+1,info['scenario']+1,info['seed'],run['config']['k'],m,u,dumps(targets),dumps(ids),*scores)
            with z.open('metrics.csv','w') as f:
                keys=['method','ndcg','recall','hr','queries','fit_ms','p50_ms','p95_ms']
                line(f,*head,*keys,'prep_ms_per_step','wall_s_per_step','finished_utc','step_sha256')
                for idx,summary,finished,sha in db.execute('SELECT idx,summary,finished,sha FROM batches WHERE run=? ORDER BY idx',(rid,)):
                    info=json.loads(summary)
                    for m in info['summary']:
                        agg[info['scenario']][m['method']].append(m['ndcg'])
                        measurements[info['scenario']][m['method']].append(m)
                        line(f,idx+1,info['scenario']+1,info['seed'],run['config']['k'],
                             *(m[x] for x in keys),info['prep_ms'],info['wall_s'],finished,sha)
            with z.open('paired.csv','w') as f:
                line(f,'scenario','method','reference','repetitions','mean_ndcg','delta_ndcg','low_demo','high_demo')
                for j,g in enumerate(agg):
                    for m,vals in g.items():
                        if not vals: continue
                        delta=[v-v0 for v,v0 in zip(vals,g['MostPopular'])]
                        pairs[j,m]=(statistics.mean(delta),*contrast(delta))
                        line(f,j+1,m,'MostPopular',len(vals),statistics.mean(vals),*pairs[j,m])
            z.writestr('report.html',overview(run,measurements,pairs))
            z.writestr('heatmap.svg',figure(agg,run))
            z.writestr('run.json',json.dumps(run,ensure_ascii=False,indent=2))
            with z.open('events.jsonl','w') as f:
                for row in db.execute("SELECT * FROM events WHERE run=? ORDER BY seq",(rid,)):
                    f.write((dumps(dict(row))+'\n').encode())
            z.writestr('README.md',"""# MAG · Только синтетическая проверка

Статус и параметры среза находятся в run.json. DONE относится только к работе демонстратора.
Откройте report.html в браузере для печати. Каждый из трёх сценариев имеет свой раздел.
Номер сценария в CSV начинается с 1 и соответствует списку scenarios. Шаг в events.jsonl начинается с 0.
Время latency_ns относится к одному запросу без оценки. p50 и p95 рассчитаны внутри шага.
prep_ms_per_step и wall_s_per_step одинаковы в шести строках одного шага. Не суммировать повторно.
В paired.csv даны парные различия средних по одинаковым синтетическим повторам относительно MostPopular.
При наличии хотя бы пяти повторов интервалы иллюстрируют бутстрэп повторов (1000 выборок, seed 274).
Пустые поля означают отсутствие оценки. Уровень 95% иллюстративный, без поправок.
Пользовательские ID имеют смысл только внутри шага. Размеры и время относятся к данной реализации.
Нельзя использовать эти данные для вывода о реальных рекомендательных системах.
""")
        out.seek(0)
        return out
    except BaseException:
        out.close()
        raise
