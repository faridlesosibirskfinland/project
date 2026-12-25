"""R01 eligibility counts only. No model or export of per-user targets."""

import duckdb, csv, io, shutil, hashlib, zipfile, json, tempfile, sys
from pathlib import Path

src = Path("data/mag_verified_cache")
out = {}
for p in ("ML1", "ML20", "AB", "GO", "OR"):
    with tempfile.TemporaryDirectory() as td, duckdb.connect() as c:
        c.execute("set threads=2; set memory_limit='850MB'")
        c.execute("set temp_directory=?", [td])
        raw = src / (p + dict(AB=".csv", GO=".gz").get(p, ".zip"))
        h = hashlib.sha256()
        with raw.open("rb") as f:
            for buf in iter(lambda: f.read(2**20), b""):
                h.update(buf)
        fpath = Path(td) / "events.csv"
        print("READ", p, h.hexdigest(), flush=True)
        if p == "OR":
            import openpyxl
            import datetime as dt

            with zipfile.ZipFile(raw) as z, fpath.open("w", newline="") as f:
                w = csv.writer(f)
                book = openpyxl.load_workbook(
                    io.BytesIO(z.read("online_retail_II.xlsx")),
                    read_only=True,
                    data_only=True,
                )
                assert len(book.worksheets) == 2
                for sheet in book:
                    for inv, i, _, qty, t, price, u, _ in sheet.iter_rows(
                        min_row=2, values_only=True
                    ):
                        if (
                            u
                            and i
                            and t
                            and str(inv).isdigit()
                            and qty > 0
                            and price > 0
                            and str(i)[0].isdigit()
                        ):
                            w.writerow(
                                [
                                    int(u),
                                    i,
                                    5,
                                    int((t - dt.datetime(1970, 1, 1)).total_seconds()),
                                ]
                            )
                book.close()
        elif p.startswith("ML"):
            with (
                zipfile.ZipFile(raw) as z,
                z.open(
                    "ml-1m/ratings.dat" if p == "ML1" else "ml-20m/ratings.csv"
                ) as a,
                fpath.open("wb") as f,
            ):
                if p == "ML1":
                    for line in a:
                        f.write(line.replace(b"::", b","))
                else:
                    next(a)
                    shutil.copyfileobj(a, f)
        else:
            fpath = raw
        if p == "GO":
            sql = """select column0::integer as u,column4::integer as i,true as pos,epoch(strptime(column1,'%Y-%m-%dT%H:%M:%SZ'))::bigint as t from read_csv(?,header=false,delim='\t',all_varchar=true)"""
        else:
            sql = """select column0 as u,column1 as i,column2::double>=4 as pos,column3::bigint as t from read_csv(?,header=false,delim=',',all_varchar=true)"""
        c.execute("create temp table events as " + sql, [str(fpath)])
        n, end = c.execute("select count(*), max(t)+1 from events").fetchone()
        assert (
            c.execute(
                "select count(*) from events where u is null or i is null or pos is null or t is null"
            ).fetchone()[0]
            == 0
        )
        info = out[p] = dict(sha256=h.hexdigest(), rows=n, end=end)
        for name, d in [("validation", 60), ("test", 30)]:
            a = end - d * 86400
            c.execute(
                "create or replace temp table targets as select distinct u,i from events where pos and t>=? and t<?",
                [a, a + 30 * 86400],
            )
            c.execute(
                "create or replace temp table hist as select u,i,bool_or(pos) as pos from events semi join (select distinct u from targets) using(u) where t<? group by u,i",
                [a],
            )
            r = c.execute(
                """with users as (select distinct u from hist where pos), catalog as (select distinct i from events where t<?)
        select count(*) as pairs,count(distinct x.u) as active_positive,count(distinct x.u) filter(where users.u is null) as cold_users,
        count(*) filter(where catalog.i is null) as outside_catalog,count(*) filter(where hist.i is not null) as repeats,
        count(distinct x.u) filter(where users.u is not null and hist.i is null and catalog.i is not null) as eligible
        from targets x left join users using(u) left join catalog using(i) left join hist using(u,i)""",
                [a],
            )
            info[name] = dict(zip([col[0] for col in r.description], r.fetchone()))
            print(p, name, info[name], flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
