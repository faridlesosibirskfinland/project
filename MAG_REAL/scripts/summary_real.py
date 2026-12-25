"""A self-contained coverage graphic, HTML report, and one line per method."""

import html, collections, io, csv


def add(z, x):
    rows = x["cells"]
    by = collections.defaultdict(list)
    methods = collections.defaultdict(list)
    for r in rows:
        by[r["profile"]].append(r)
        methods[r["method"]].append(r)

    def n(a, s="OK"):
        return sum(r["status"] == s for r in a)

    esc = html.escape

    def group(a):
        return sum(n(v) > 0 for v in a.values())

    top = f"{group(methods)} / {len(methods)} методов · {n(rows)} / {len(rows)} шагов · {n(rows, 'BLOCKED')} без входов · {n(rows, 'ERROR')} с ошибками"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1030" height="830" viewBox="0 0 1030 830"><rect width="100%" height="100%" fill="white"/><g font-family="Segoe UI,Arial,sans-serif" fill="#192e51">',
        '<text x="30" y="46" font-weight="bold" font-size="26">MAG · Фактическое покрытие реальных входов</text>',
        '<text x="30" y="84" font-size="19">' + top + "</text>",
    ]
    for i, (p, a) in enumerate(sorted(by.items())):
        xx = 28 + (i % 7) * 140
        yy = 115 + (i // 7) * 89
        color = (
            "#dcf6ef"
            if n(a) == len(a)
            else "#ffdae0"
            if n(a, "ERROR")
            else "#ffeecc"
            if n(a, "BLOCKED")
            else "#edf1f8"
        )
        parts.append(
            f'<g transform="translate({xx},{yy})"><title>{esc(x["labels"][p])}</title><rect width="129" height="78" rx="8" fill="{color}"/><text x="64" y="32" font-weight="bold" font-size="19" text-anchor="middle">{p}</text><text x="64" y="57" text-anchor="middle" font-size="17">{n(a)} / {len(a)}</text></g>'
        )
    parts.extend(
        [
            '<text x="30" y="677" font-size="16">Готово · зелёный. Нет входов · жёлтый. Ошибка · розовый. В очереди · серый.</text>',
            f'<text x="30" y="794" font-size="15">Серия {x["run"]["id"]} · {x["run"]["status"]} · Технические фрагменты. Научная оценка не проводилась.</text></g></svg>',
        ]
    )
    svg = "".join(parts)
    z.writestr("coverage.svg", svg)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow("method tier ok planned missing failed waiting".split())
    for name, a in sorted(methods.items()):
        w.writerow(
            [
                name,
                a[0]["tier"],
                n(a),
                len(a),
                n(a, "BLOCKED"),
                n(a, "ERROR"),
                n(a, "WAIT"),
            ]
        )
    z.writestr("methods.csv", buf.getvalue().encode("utf-8-sig"))
    page = [
        '<!doctype html><html lang="ru"><meta charset="utf-8"><title>MAG · Отчёт по реальным фрагментам</title><style>body{margin:2em auto;max-width:1100px;padding:0 12px;color:#192e51;font:16px/1.5 Segoe UI,Arial,sans-serif}svg{width:100%;height:auto}td,th{padding:6px;border-bottom:1px solid #dfe7ef;text-align:left}th{background:#edf1f8}table{width:100%;border-collapse:collapse;font-size:14px}p{color:#465a76}</style>',
        svg,
        f"<p>Матрица V2 — {n(rows[:538])} из 538. Дополнительные пробы — {n(rows[538:])} из {len(rows[538:])}. Дополнительные пробы не закрывают пропуски V2.</p>",
        "<h2>Методы без успешных шагов</h2><p>",
        esc(", ".join(m for m, a in sorted(methods.items()) if not n(a)) or "Нет"),
        "</p><h2>Шаги по профилям</h2><p>Время включает один вызов модели. Пропуски метрик не равны нулю. Значения сравнивайте только внутри одной задачи на одинаковых входах. Подробнее в README_RU.txt.</p>",
    ]

    def fmt(v):
        return "—" if v is None else str(round(v, 5))

    for p, a in sorted(by.items()):
        page += [
            "<h3>",
            p,
            " · ",
            esc(x["labels"][p]),
            "</h3><table><tr><th>Задача</th><th>Метод</th><th>Вид кода</th><th>Статус</th><th>мс</th><th>nDCG@10</th><th>Recall@10</th><th>RMSE</th><th>n</th></tr>",
        ]
        for r in a:
            page.append(
                "<tr>"
                + "".join(
                    "<td>" + esc(s) + "</td>"
                    for s in [r["task"], r["method"], r["tier"], r["status"]]
                    + [fmt(r.get(k)) for k in ("ms", "ndcg10", "recall10", "rmse", "n")]
                )
                + "</tr>"
            )
        page.append("</table>")
        for reason in sorted(set(r["detail"] for r in a if r["detail"])):
            page.append("<p>" + esc(reason) + "</p>")
    z.writestr("report.html", "".join(page) + "</html>")
