"""An offline, printable overview of an immutable synthetic export."""
from html import escape
from statistics import mean

import example


def number(x, digits=4):
    return f"{x:.{digits}f}".replace(".", ",")


def overview(run, groups, contrasts):
    k = run['config']['k']
    name = escape(run['id'])
    pages = []
    for i, g in enumerate(groups):
        count = len(g['MostPopular'])
        scenario = escape(example.SCENARIOS[i])
        rows = []
        if count:
            for m, items in g.items():
                avg = {key: mean(x[key] for x in items)
                       for key in ('ndcg', 'recall', 'hr', 'fit_ms', 'p50_ms', 'p95_ms')}
                delta, lo, hi = contrasts[i, m]
                rows.append(dict(avg, method=m, delta=delta, lo=lo, hi=hi))
        rows.sort(key=lambda r: (-r['ndcg'], r['p95_ms']))
        quality, paired, timing = [], [], []
        for row in rows:
            m = escape(row['method'])
            n, d = row['ndcg'], row['delta']
            lo, hi = row['lo'], row['hi']
            style = 'bar ref' if m == 'MostPopular' else 'bar'
            quality.append(f'<tr><th>{m}</th><td class="scale"><div class="track"><span class="{style}" style="width:{n*100:.3f}%"></span></div></td>'
                           f'<td><b>{number(n)}</b></td><td>{number(row["recall"])}</td><td>{number(row["hr"])}</td></tr>')
            if m != 'MostPopular':
                # Common scale for the three synthetic scenarios, from -1 to +1.
                interval = f'{number(lo)} … {number(hi)}' if lo != '' else '—'
                whisker = '' if lo == '' else f'<i style="left:{(1+lo)*50}%;width:{(hi-lo)*50}%"></i>'
                paired.append(f'<tr><th>{m}</th><td class="scale"><div class="ci">{whisker}'
                              f'<span style="left:{(d+1)*50}%"></span></div></td><td><b>{number(d)}</b></td>'
                              f'<td>{interval}</td></tr>')
            timing.append(f'<tr><th>{m}</th><td>{number(row["fit_ms"],3)}</td><td>{number(row["p50_ms"],3)}</td>'
                          f'<td>{number(row["p95_ms"],3)}</td><td>{count*example.N}</td></tr>')
        content = f"""
        <h2>Качество выдачи <small>Top-{k} · среднее по повторам</small></h2>
        <table><thead><tr><th>Метод</th><th class="scale">nDCG от 0 до 1</th><th>nDCG</th><th>Recall</th><th>HR</th></tr></thead>
        <tbody>{''.join(quality)}</tbody></table>
        <h2>Разность nDCG с MostPopular <small>парные повторы</small></h2>
        <table><thead><tr><th>Метод</th><th class="scale">−1　　　　 0　　　　 +1</th><th>Разность</th><th>Интервал 95 %</th></tr></thead>
        <tbody>{''.join(paired)}</tbody></table>
        <p>Точка справа от центра означает большее среднее nDCG. Интервалы показываем от 5 повторов.
        Используем 1 000 бутстрэп-выборок по повторам без поправки на число сравнений.</p>
        <h2>Вычислительные затраты <small>время в мс</small></h2>
        <table><thead><tr><th>Метод</th><th>Подготовка модели</th><th>p50 выдачи</th><th>p95 выдачи</th><th>Запросов</th></tr></thead>
        <tbody>{''.join(timing)}</tbody></table>
        <p>В таблице даны средние отдельных процентилей по повторам. Время зависит от среды и нагрузки.
        GenreCos и Hybrid используют дополнительные признаки. Этот пример предназначен для проверки отчётности.</p>""" if count else '<p>Завершённых шагов по этому сценарию пока нет.</p>'
        pages.append(f"""<article><header><b>MAG</b> <span>СИНТЕТИЧЕСКАЯ ПРОВЕРКА</span>
        <strong>{i+1:02d} / 03</strong></header><h1>{scenario}</h1>
        <div class="meta">Серия {name} · {escape(run['state'])} · {run['done']} из {run['total']} шагов · Повторов в сценарии — {count}</div>
        {content}<footer>Источник · scenario = {i+1} в metrics.csv, paired.csv и per_query.csv. Снимок {escape(run['snapshot'])}.<br>
        Не использовать для научных выводов о реальных данных.</footer></article>""")
    return """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>MAG · Отчёт контрольной серии</title><style>
    *{box-sizing:border-box}body{margin:0;background:#edf2f7;font:14px Arial,sans-serif;color:#152743;font-variant-numeric:tabular-nums}
    article{max-width:895px;min-width:640px;margin:26px auto;background:white;padding:36px 46px;break-after:page}
    article:last-child{break-after:auto}header{font-weight:bold;font-size:12px;letter-spacing:1px;color:#234ebe;border-bottom:2px solid #2756dc;padding-bottom:12px}
    header b{font-size:21px;letter-spacing:-1px;margin-right:15px}strong,small{float:right}strong{padding-top:7px}
    h1{font-size:31px;letter-spacing:-1px;margin:17px 0 7px}small{font-size:12px;font-weight:400;color:#526282}
    .meta{font-size:13px;color:#53657c}h2{font-size:18px;margin:24px 0 9px}table{width:100%;border-collapse:collapse;font-size:13px}
    th,td{padding:7px 8px;border-block-end:1px solid #dfe6f2;text-align:right}th:first-child{text-align:left;width:19%}thead{background:#edf3ff;color:#324561}
    .scale{width:34%;text-align:center}.track,.bar{height:9px;border-radius:2px;display:block}.track,.ci{background:#edf2fb}.bar{background:#2958d6}.ref{background:#64748b}
    .ci{position:relative;height:13px}.ci:before{content:'';position:absolute;left:50%;height:100%;border-left:1px dashed #536581}
    .ci span,.ci i{position:absolute;background:#048579;display:block}.ci span{height:9px;width:9px;top:2px;margin-left:-4px;border-radius:100%}.ci i{height:3px;top:5px}
    p,footer{font-size:12px;line-height:1.45;color:#455977}footer{margin-top:20px;border-top:1px solid #aebdd6;padding-top:10px}
    @page{size:A4;margin:13mm}@media print{body{background:white;print-color-adjust:exact;-webkit-print-color-adjust:exact}article{padding:0;margin:0}th,td{padding:5px 6px}}
    </style><body>""" + ''.join(pages) + '</body></html>'

