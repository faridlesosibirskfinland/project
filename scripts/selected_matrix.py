"""Publish disposition of each registry key separately from legacy component coverage."""

import json
from study_inventory import ROOT, build, read
from full_study_approval import EDITIONS


def main():
    releases = {e: read(ROOT / r["path"]) for e, r in EDITIONS.items()}
    active_keys = {tuple(key): e for e, r in releases.items() for key in r["cells"]}
    archives = {e: read(ROOT / ("MAG_REAL/science/" + e + "_completed.json")) for e in ("A1", "A2")}
    closed = {tuple(key): e for e, r in archives.items() for key in r["cells"]}
    assert len(active_keys) == 22 and len(closed) == 10 and not active_keys.keys() & closed.keys()
    matrix = build()
    assert json.loads(json.dumps(matrix)) == read(ROOT / "project/FULL_STUDY_MATRIX.json")
    entries = []
    for row in matrix["cells"]:
        key = list(row["key"])
        t, p, m = key
        active = tuple(key) in active_keys
        if active:
            edition = active_keys[tuple(key)]
            release = releases[edition]
        owner = "developer"
        action = "Квалифицировать исполнителя, привязать входы и зарегистрировать протокол."
        dep = "effective config, isolation, memory, evaluation"
        if not row["factory"]:
            action = "Подключить полный цикл обучения, прогноза и оценки для " + row["block"] + "."
            dep = row["defect"]
        if p == "KL":
            owner, action, dep = "owner", "Согласовать обработку пересечения.", "169782 train/test pairs"
        elif t == "R22":
            owner, action, dep = (
                "owner",
                "Подтвердить локальный доступ и официальный оценщик.",
                "MPD rights and hidden evaluator",
            )
        elif m in {"P5", "TIGER", "KBRD", "KGSF"}:
            dep = "verify licensing, upstream weights, input artifacts and hashes"
        elif t == "R16":
            dep = "unverified time, static replacement requires owner decision"
        elif t == "X05":
            dep = "full row counts, train dictionaries, memory, independent metrics"
        elif t == "R01" and m == "EASE" and not active:
            dep = "exact solver, disk and RAM on student hardware"
        elif t == "R17":
            dep = "reviewerID identity, aligned two-domain training"
        elif t == "X08":
            dep = "pre-registered calibration criteria and support"
        log = "logs/start29_scope_20261229_045520_4JwmQZ.log"
        if t == "X05":
            log = "logs/start29_updates_20261229_051336_RSl3XY.log"
        if t == "R10" and m in {"MostPopular", "PersonalFreq", "LastBasket","ItemKNN"}:
            log = "logs/a3_r10_20261230_035512_gZzONE.log"
            dep = "Absolute-time controls only. Register ties, priority, input isolation and order masks."
            if p == "IC":
                dep = (
                    "Relative order only. Separate chronology required before using absolute-time components."
                )
            action = "Проверить сбор полных заказов и маску, изоляцию и единый каталог до допуска R10."
        if t == "R17" and m in ("MostPopular", "BPR-MF", "CoNet"):
            log = "logs/fix203_transfer_20261229_055234_QUyq2o.log"
        if (t == "R23" and m in ("MostPopular", "ItemKNN", "BPR-MF", "iALS", "EASE")) or (
            t == "R01"
            and p == "ML1"
            and m
            in (
                "BPR-MF",
                "UserKNN",
                "PureSVD",
                "Random",
                "RecentPop",
                "ItemKNN-BM25",
                "AsymKNN",
                "P3α",
                "RP3β",
            )
        ):
            log = "logs/start29_replay_20261229_051534_DXgBhY.log"
        if (
            t in ("R01", "R23")
            and p == "ML1"
            and m in ("MostPopular", "ItemKNN", "BPR-MF", "iALS", "EASE", "MultiVAE", "LightGCN")
        ):
            log = "logs/fix203_replay_20261229_055155_2mYo4k.log"
            dep = "Shared prediction control only. Register selection, target and isolation before use."
        if t == "R01" and p in ("ML20", "AB", "GO") and m == "EASE":
            log = "logs/a2_disk_20261229_065200_W0Yneu.log"
            dep = (
                "Exact disk EASE fixture passed. Need scratch capacity, OS isolation and full worker budget."
            )
            action = (
                "Проверить место на временном томе, память и изолированное выполнение с полным каталогом."
            )
        if active:
            owner, action, dep = (
                "student",
                f"Запустить {edition}. Вернуть ZIP с первыми метриками и итогом или при ошибке.",
                f"Windows AppContainer, {p}, CPU, disk, RAM",
            )
        entries.append(
            dict(
                block=row["block"],
                task=t,
                profile=p,
                method=m,
                status="PENDING_NATIVE" if active else "DEFERRED",
                evidence=EDITIONS[edition]["path"]
                if active
                else "project/FULL_STUDY_MATRIX.json#" + row["implementation"],
                reason=f"{edition} Windows native preflight and scientific receipt pending"
                if active
                else row["defect"],
                owner=owner,
                action=action,
                dependency=dep,
                release=release["release_id"] if active else None,
                log=release["evidence"][0]["path"] if active else log,
            )
        )
        if tuple(key) in closed:
            past = closed[tuple(key)]
            completed = archives[past]
            assert not active
            entries[-1].update(
                status=completed["status"],
                release=completed["release_id"],
                owner="owner",
                action=f"Рассмотреть научную приёмку {past}. Повторный запуск исключён.",
                reason=None,
                dependency=completed["owner_acceptance"],
                evidence=f"MAG_REAL/science/{past}_completed.json",
                log="logs/a2_complete_20261229_063457_f1eyWp.log"
                if past == "A1"
                else "logs/a3_complete_20261230_034221_t1V2GX.log",
            )
    count = sum(e["status"] == "PENDING_NATIVE" for e in entries)
    done = sum(e["status"].endswith("_EXECUTION_COMPLETE") for e in entries)
    assert done == 10
    assert count == len(active_keys) > 0 and len(entries) == 538
    (ROOT / "project/SCIENTIFIC_MATRIX.json").write_text(
        json.dumps(entries, ensure_ascii=False, indent=1) + "\n"
    )
    print(
        "Completed", done, "Selected", count, "deferred", len(entries) - count - done, "target", len(entries)
    )


if __name__ == "__main__":
    main()
