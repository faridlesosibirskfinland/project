#!/usr/bin/env python3
"""Independent tiny AV/CR archive controls, not a scientific study or gate.

Run from the repository root:
    bash scripts/log_task.sh ctr_full_controls python scripts/check_ctr_full_block.py
Uses only the standard library and existing full_core readers. No downloads.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in
                ("MAG_REAL/scripts", "MAG_Handoff/app", "checked/scripts", "scripts")]
from ctr_full_block import CTRFullBlock, FeatureSpec, SourceSpec, SplitSpec
from full_core import full_rows


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixtures(profile):
    width = 23 if profile == "AV" else 40
    numeric = 2 if profile == "AV" else 1
    category = 3 if profile == "AV" else 14
    group = 4 if profile == "AV" else 15
    rows = []
    categories = ["red", "blue", "red", "blue", "rare", "red"]
    numbers = ["2", "4", "6", "8", "10", ""]
    for i in range(12):
        row = [str(i % 2)] + [str(c + 10) for c in range(1, width)]
        if profile == "AV":
            row[1] = str(14102100 + i)
        row[numeric] = numbers[i] if i < 6 else str(1000000 * i)
        row[category] = categories[i] if i < 6 else "heldout_only"
        row[group] = "train_group" if i < 6 else ("validation_group" if i < 9 else "test_group")
        rows.append(row)
    features = FeatureSpec(
        categorical_columns=(category,), numeric_columns=(numeric,),
        ignored_columns=tuple(c for c in range(1, width) if c not in (numeric, category)),
        min_category_count=2, rare_category="zero", categorical_missing="category",
        unknown_category="zero", hashing="none", numeric_missing="mean",
        numeric_transform="standardize", zero_variance="unit", missing_indicators=True)
    if profile == "AV":
        split = SplitSpec("column", 1, 14102100, 14102106, 14102109, 14102112,
                          "reject", True, (group,), "reject_cross_partition")
    else:
        split = SplitSpec("row", None, 0, 6, 9, 12, "reject", True,
                          (group,), "reject_cross_partition")
    return rows, split, features, numeric, category, group


def archive(path, profile, rows):
    if profile == "AV":
        names = ["id", "click", "hour"] + [f"f{i}" for i in range(2, 23)]
        text = ",".join(names) + "\n"
        text += "".join(",".join([str(i + 1000)] + row) + "\n" for i, row in enumerate(rows))
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("train", text)
    else:
        data = ("".join("\t".join(row) + "\n" for row in rows)).encode()
        with tarfile.open(path, "w:gz") as z:
            info = tarfile.TarInfo("train.txt")
            info.size = len(data)
            info.mtime = 0
            z.addfile(info, io.BytesIO(data))
    return SourceSpec(profile, sha(path), len(rows))


def manifest(result):
    return json.loads((Path(result["directory"]) / "manifest.json").read_text())


def records(result, part, kind):
    document = manifest(result)
    output = []
    for shard in document["outputs"][part]:
        path = Path(result["directory"]) / shard[kind]
        output.extend(json.loads(line) for line in path.read_text().splitlines())
    return output


class Controls(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mag_ctr_full_")
        self.root = Path(self.temp.name)

    def tearDown(self):
        # Windows does not delete files carrying the advisory read-only flag.
        for path in self.root.rglob("*"):
            if path.is_file():
                path.chmod(0o600)
        self.temp.cleanup()

    def block(self, profile="AV", suffix="a", rows=None, split=None, features=None):
        original, default_split, default_features, *_ = fixtures(profile)
        rows = original if rows is None else rows
        path = self.root / f"{profile}-{suffix}.archive"
        source = archive(path, profile, rows)
        return CTRFullBlock(self.root / "jobs", source, split or default_split,
                            features or default_features, shard_rows=4), path

    def test_av_suffix_cannot_fit_training_features(self):
        base, split, features, numeric, category, _ = fixtures("AV")
        first, path = self.block(rows=base)
        result = first.prepare_archive("base", path, lambda: False)
        changed = [list(row) for row in base]
        for i in range(6, 12):
            changed[i][numeric] = str(-10**12 * (i + 1))
            changed[i][category] = "different_unseen_suffix"
            changed[i][0] = str(1 - int(changed[i][0]))
        second, path2 = self.block(suffix="changed", rows=changed)
        altered = second.prepare_archive("altered", path2, lambda: False)
        self.assertEqual(result["feature_state_sha256"], altered["feature_state_sha256"])
        self.assertEqual(result["training_fingerprint"], altered["training_fingerprint"])
        self.assertNotEqual(result["source_stream_sha256"], altered["source_stream_sha256"])
        self.assertNotEqual(manifest(result)["outputs"]["test"], manifest(altered)["outputs"]["test"])
        self.assertEqual(result["counts"], dict(train=6, validation=3, test=3, excluded=0))
        self.assertEqual(result["source_records"], 12)
        state = json.loads((Path(result["directory"]) / "feature_state.json").read_text())
        self.assertEqual(state["numeric"][str(numeric)]["n"], 5)
        self.assertEqual(state["numeric"][str(numeric)]["missing"], 1)
        self.assertEqual(state["numeric"][str(numeric)]["mean"], 6.0)
        self.assertEqual(state["numeric"][str(numeric)]["population_variance"], 8.0)
        with sqlite3.connect(Path(result["directory"]) / "vocabulary.sqlite") as db:
            self.assertEqual(db.execute("SELECT value,n FROM counts ORDER BY value").fetchall(),
                             [("blue", 2), ("rare", 1), ("red", 3)])
            self.assertEqual(db.execute("SELECT value,id FROM vocabulary ORDER BY id").fetchall(),
                             [("blue", 1), ("red", 2)])
        train = records(result, "train", "features")
        self.assertEqual([row["categorical"] for row in train], [[2], [1], [2], [1], [0], [2]])
        self.assertAlmostEqual(train[0]["numeric"][0], -2**0.5)
        self.assertEqual(train[-1]["numeric"], [0.0])
        self.assertEqual(train[-1]["missing"], [1])
        self.assertTrue(all(row["categorical"] == [0] for row in records(result, "test", "features")))
        for part in ("train", "validation", "test"):
            x = records(result, part, "features")
            y = records(result, part, "labels")
            self.assertEqual([row["index"] for row in x], [row["index"] for row in y])
            self.assertTrue(all("label" not in row for row in x))
        self.assertFalse(result["model_admission"])
        self.assertFalse(result["os_label_isolation"])

    def test_cr_stream_and_explicit_row_split(self):
        block, path = self.block("CR")
        seen = []
        exhausted = []

        def stream():
            for record in full_rows(path, "CR", lambda: False):
                seen.append(record[0])
                yield record
            exhausted.append(True)

        result = block.prepare_full("cr", stream(), lambda: False)
        self.assertEqual(len(seen), 12)
        self.assertEqual(set(seen), {"train.txt"})
        self.assertEqual(exhausted, [True])
        self.assertEqual(manifest(result)["group_count"], 3)
        self.assertTrue(result["source_complete"] and result["materialized"])
        self.assertEqual([row["index"] for row in records(result, "test", "labels")], [9, 10, 11])

    def test_interruption_resume_is_byte_comparable(self):
        block, path = self.block("CR")

        def interrupted():
            for i, record in enumerate(full_rows(path, "CR", lambda: False)):
                if i == 5:
                    raise InterruptedError("CONTROL_INTERRUPT")
                yield record

        with self.assertRaises(InterruptedError):
            block.prepare_full("resume", interrupted(), lambda: False)
        checkpoint = json.loads((self.root / "jobs/resume/checkpoint.json").read_text())
        self.assertEqual(checkpoint["consumed"], 4)
        self.assertFalse(checkpoint["source_complete"])
        self.assertFalse(checkpoint["materialized"])
        resumed = block.prepare_archive("resume", path, lambda: False)
        direct = block.prepare_archive("direct", path, lambda: False)
        self.assertEqual(resumed["manifest_sha256"], direct["manifest_sha256"])
        self.assertEqual(resumed["training_fingerprint"], direct["training_fingerprint"])

    def test_resume_rejects_changed_prefix_source_and_truncation(self):
        block, path = self.block()
        original = list(full_rows(path, "AV", lambda: False))

        def interrupted():
            yield from original[:5]
            raise InterruptedError("CONTROL_INTERRUPT")

        with self.assertRaises(InterruptedError):
            block.prepare_full("resume", interrupted(), lambda: False)
        altered = [(name, list(row)) for name, row in original]
        altered[1][1][0] = str(1 - int(altered[1][1][0]))
        with self.assertRaisesRegex(ValueError, "RESUME_SOURCE_CHANGED"):
            block.prepare_full("resume", iter(altered), lambda: False)
        with self.assertRaisesRegex(ValueError, "SOURCE_TRUNCATED"):
            block.prepare_full("resume", iter(original[:2]), lambda: False)
        new_source = replace(block.source, archive_sha256="0" * 64)
        replacement = CTRFullBlock(block.root, new_source, block.split, block.features, shard_rows=4)
        with self.assertRaisesRegex(ValueError, "RESUME_SPEC_CHANGED"):
            replacement.prepare_full("resume", iter(original), lambda: False)
        path.write_bytes(b"changed archive")
        with self.assertRaisesRegex(ValueError, "SOURCE_CHANGED"):
            block.prepare_archive("resume", path, lambda: False)

    def test_completed_source_is_distinct_from_completed_materialization(self):
        block, path = self.block()

        class InterruptFit(CTRFullBlock):
            def _materialize(self, job, state, stop):
                raise InterruptedError("CONTROL_AFTER_SOURCE")

        interrupted = InterruptFit(block.root, block.source, block.split, block.features, shard_rows=4)
        with self.assertRaises(InterruptedError):
            interrupted.prepare_archive("after-source", path, lambda: False)
        checkpoint = json.loads((block.root / "after-source/checkpoint.json").read_text())
        self.assertTrue(checkpoint["source_complete"])
        self.assertFalse(checkpoint["materialized"])
        original = list(full_rows(path, "AV", lambda: False))
        with self.assertRaisesRegex(ValueError, "SOURCE_TRUNCATED"):
            block.prepare_full("after-source", iter(original[:-1]), lambda: False)
        changed = [(name, list(row)) for name, row in original]
        changed[-1][1][0] = str(1 - int(changed[-1][1][0]))
        with self.assertRaisesRegex(ValueError, "RESUME_SOURCE_CHANGED"):
            block.prepare_full("after-source", iter(changed), lambda: False)
        result = block.prepare_archive("after-source", path, lambda: False)
        self.assertTrue(result["materialized"])
        with self.assertRaisesRegex(ValueError, "RESUME_SOURCE_CHANGED"):
            block.prepare_full("after-source", iter(changed), lambda: False)

    def test_interrupted_derived_database_is_rebuilt_from_durable_shards(self):
        block, path = self.block("CR")
        calls = 0

        def stop():
            nonlocal calls
            if list((block.root / "derived").glob("build-*")):
                calls += 1
                return calls == 3
            return False

        with self.assertRaises(InterruptedError):
            block.prepare_archive("derived", path, stop)
        checkpoint = json.loads((block.root / "derived/checkpoint.json").read_text())
        self.assertTrue(checkpoint["source_complete"])
        self.assertFalse(checkpoint["materialized"])
        self.assertTrue(list((block.root / "derived").glob("build-*")))
        self.assertFalse((block.root / "derived/artifacts").exists())
        recovered = block.prepare_archive("derived", path, lambda: False)
        direct = block.prepare_archive("derived-direct", path, lambda: False)
        self.assertEqual(recovered["manifest_sha256"], direct["manifest_sha256"])
        self.assertFalse(list((block.root / "derived").glob("build-*")))

    def test_process_crash_during_raw_publication_recovers(self):
        block, path = self.block("CR")
        child = r'''
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/"scripts"))
from check_ctr_full_block import CTRFullBlock, SourceSpec, fixtures, sha
path=Path(sys.argv[1]); root=Path(sys.argv[2]); when=sys.argv[3]
rows,split,features,*_=fixtures("CR")
block=CTRFullBlock(root,SourceSpec("CR",sha(path),len(rows)),split,features,shard_rows=4)
replace=os.replace
def crash(source,target):
    if Path(source).name.startswith("raw-write-"):
        if when=="before":
            with open(source,"r+b") as stream:
                stream.truncate(7)
                stream.flush()
                os.fsync(stream.fileno())
        else:
            replace(source,target)
        os._exit(73)
    return replace(source,target)
os.replace=crash
block.prepare_archive(when,path,lambda:False)
'''
        direct = block.prepare_archive("crash-direct", path, lambda: False)
        for when in ("before", "after"):
            result = subprocess.run([sys.executable, "-c", child, str(path), str(block.root), when],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 73, result.stderr)
            checkpoint = json.loads((block.root / when / "checkpoint.json").read_text())
            self.assertEqual(checkpoint["consumed"], 0)
            self.assertFalse(checkpoint["source_complete"])
            recovered = block.prepare_archive(when, path, lambda: False)
            self.assertEqual(recovered["manifest_sha256"], direct["manifest_sha256"])
            self.assertFalse(list((block.root / when).glob("raw-write-*.tmp")))

    def test_archive_replacement_between_hash_and_reader_is_rejected(self):
        block, path = self.block("AV")
        changed, *_ = fixtures("AV")
        changed[-1][0] = str(1 - int(changed[-1][0]))
        real_reader = full_rows

        def replaced(source_path, profile, stop):
            archive(source_path, profile, changed)
            yield from real_reader(source_path, profile, stop)

        with patch("full_core.full_rows", replaced):
            with self.assertRaisesRegex(ValueError, "SOURCE_CHANGED"):
                block.prepare_archive("archive-race", path, lambda: False)
        self.assertFalse((block.root / "archive-race/artifacts").exists())
        checkpoint = json.loads((block.root / "archive-race/checkpoint.json").read_text())
        self.assertFalse(checkpoint["source_complete"])
        self.assertFalse(checkpoint["materialized"])

    def test_group_integrity_is_enforced(self):
        rows, _, _, _, _, group = fixtures("AV")
        rows[6][group] = rows[0][group]
        block, path = self.block(rows=rows)
        with self.assertRaisesRegex(ValueError, "GROUP_CROSSES_PARTITION"):
            block.prepare_archive("crossing", path, lambda: False)
        self.assertFalse((block.root / "crossing/artifacts").exists())

    def test_excluded_rows_are_consumed_and_groups_not_split(self):
        rows, split, features, *_ = fixtures("CR")
        split = replace(split, test_stop=11, out_of_range="exclude", group_columns=())
        block, path = self.block("CR", rows=rows, split=split)
        result = block.prepare_archive("exclude", path, lambda: False)
        self.assertEqual(result["source_records"], 12)
        self.assertEqual(result["counts"], dict(train=6, validation=3, test=2, excluded=1))
        self.assertEqual(len(records(result, "test", "labels")), 2)

    def test_settings_are_required_and_not_guessed(self):
        rows, split, features, numeric, category, _ = fixtures("AV")
        with self.assertRaises(TypeError):
            FeatureSpec()
        with self.assertRaises(TypeError):
            SplitSpec()
        source = SourceSpec("AV", "0" * 64, 12)
        with self.assertRaisesRegex(ValueError, "HASHING_NOT_IMPLEMENTED"):
            CTRFullBlock(self.root, source, split, replace(features, hashing="arbitrary"))
        with self.assertRaisesRegex(ValueError, "FEATURE_COLUMNS"):
            CTRFullBlock(self.root, source, split, replace(features, categorical_columns=(0,)))
        with self.assertRaisesRegex(ValueError, "FEATURE_COVERAGE"):
            CTRFullBlock(self.root, source, split, replace(features, ignored_columns=()))
        with self.assertRaisesRegex(ValueError, "SPLIT_BOUNDS"):
            CTRFullBlock(self.root, source, replace(split, test_start=split.validation_start), features)

    def test_bounded_lookup_cache_preserves_rare_unknown_and_outputs(self):
        rows, _, features, _, category, _ = fixtures("CR")
        for i in range(6, 12):
            rows[i][category] = "rare" if i % 2 else "red"
        features = replace(features, unknown_category="reject")
        prototype, path = self.block("CR", rows=rows, features=features)
        lookup_counts = []
        results = []
        connect = sqlite3.connect
        for limit in (0, 1, 128):
            lookups = []

            class CountConnection(sqlite3.Connection):
                def execute(self, sql, *args, **kwargs):
                    if sql.startswith("SELECT id FROM vocabulary"):
                        lookups.append(1)
                    return super().execute(sql, *args, **kwargs)

            def counted(*args, **kwargs):
                return connect(*args, **kwargs, factory=CountConnection)

            block = CTRFullBlock(prototype.root, prototype.source, prototype.split,
                                 features, shard_rows=4, cache_entries=limit)
            with patch("ctr_full_block.sqlite3.connect", counted):
                result = block.prepare_archive(f"cache-{limit}", path, lambda: False)
            results.append(result)
            lookup_counts.append(len(lookups))
        for result in results[1:]:
            self.assertEqual(result["feature_state_sha256"], results[0]["feature_state_sha256"])
            self.assertEqual(result["training_fingerprint"], results[0]["training_fingerprint"])
            self.assertEqual(manifest(result)["outputs"], manifest(results[0])["outputs"])
        self.assertEqual(lookup_counts[0], 12)
        self.assertLess(lookup_counts[-1], lookup_counts[0])
        self.assertEqual([r["categorical"] for r in records(results[-1], "test", "features")],
                         [[0], [2], [0]])
        # A cache hit for a known rare value must not allow a genuinely unknown one.
        rows[-1][category] = "unknown_not_rare"
        changed, changed_path = self.block("CR", suffix="unknown", rows=rows, features=features)
        for limit in (0, 1, 128):
            block = CTRFullBlock(changed.root, changed.source, changed.split,
                                 features, shard_rows=4, cache_entries=limit)
            with self.assertRaisesRegex(ValueError, "UNKNOWN_CATEGORY_REJECTED"):
                block.prepare_archive(f"unknown-{limit}", changed_path, lambda: False)

    def test_artifact_tampering_is_rejected(self):
        block, path = self.block()
        result = block.prepare_archive("immutable", path, lambda: False)
        artifact = Path(result["directory"]) / manifest(result)["outputs"]["train"][0]["features"]
        artifact.chmod(0o600)
        artifact.write_bytes(artifact.read_bytes() + b"{}\n")
        with self.assertRaisesRegex(ValueError, "ARTIFACT_CHANGED"):
            block.prepare_archive("immutable", path, lambda: False)


if __name__ == "__main__":
    print("PURPOSE: bounded full CTR input-layer controls; no study or admission", flush=True)
    unittest.main(verbosity=2)
