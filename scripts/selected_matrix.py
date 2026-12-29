"""Publish disposition of each registry key separately from legacy component coverage."""

import json
from study_inventory import ROOT, build, read
from full_study_approval import SELECTED_PATH


def main():
    release = read(ROOT / SELECTED_PATH)
    matrix = build()
    assert json.loads(json.dumps(matrix)) == read(ROOT / "project/FULL_STUDY_MATRIX.json")
    entries = []
    for row in matrix["cells"]:
        key = list(row["key"])
        t, p, m = key
        active = key in release["cells"]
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
        if active:
            owner, action, dep = (
                "student",
                "Обновить A1 до win203.1. Вернуть ZIP после первой операции или ошибки.",
                "Windows AppContainer, ML1, CPU, disk, RAM",
            )
        entries.append(
            dict(
                block=row["block"],
                task=t,
                profile=p,
                method=m,
                status="FIX_AWAITING_NATIVE" if active else "DEFERRED",
                evidence=SELECTED_PATH
                if active
                else "project/FULL_STUDY_MATRIX.json#" + row["implementation"],
                reason="26f998a BLOCKED WinError 203 before split, win203.1 pending native"
                if active
                else row["defect"],
                owner=owner,
                action=action,
                dependency=dep,
                release=release["release_id"] if active else None,
                log=release["evidence"][0]["path"] if active else log,
            )
        )
    count = sum(bool(e["release"]) for e in entries)
    assert count == len(release["cells"]) > 0 and len(entries) == 538
    (ROOT / "project/SCIENTIFIC_MATRIX.json").write_text(
        json.dumps(entries, ensure_ascii=False, indent=1) + "\n"
    )
    print("Selected", count, "deferred", len(entries) - count, "target", len(entries))


if __name__ == "__main__":
    main()
