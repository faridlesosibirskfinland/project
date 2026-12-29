"""Small independent source and Windows receipt controls. No production data."""

import gzip
import io
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / name) for name in ("MAG_REAL/scripts", "MAG_Handoff/app", "checked/scripts", "scripts")
]
from r01_sources import FILES, prepare
from boot import sha
from thesis import digest
from full_study_executor import registered_event_rows
from native_start import matches
from check_r01_windows import LIBRARY_CHECKS


def create(path, profile):
    # All sources have one event on each interval boundary.
    if profile == "GO":
        with gzip.open(path, "wt") as stream:
            for i in range(3):
                stream.write(f"1\t1970-01-01T00:00:0{i}Z\t0\t0\t{i}\n")
        return
    if profile == "OR":
        contents = io.BytesIO()
        xml = '<root xmlns="urn:sheet">'
        with zipfile.ZipFile(contents, "w") as nested:
            nested.writestr("xl/workbook.xml", xml + "<sheet/><sheet/></root>")
            nested.writestr(
                "xl/sharedStrings.xml",
                xml
                + "".join(
                    "<s>" + v + "</s>"
                    for v in ("Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID")
                )
                + "</root>",
            )
            for sheet, ids in enumerate(((0, 1), (2,)), 1):
                data = (
                    '<row r="1">'
                    + "".join(f'<c r="{c}1" t="s"><v>{i}</v></c>' for i, c in enumerate("ABDEFG"))
                    + "</row>"
                )
                for i in ids:
                    values = (123, str(i), 1, 25569 + i / 86400, 5, 1)
                    data += (
                        f'<row r="{i + 2}">'
                        + "".join(f'<c r="{c}{i + 2}"><v>{v}</v></c>' for c, v in zip("ABDEFG", values))
                        + "</row>"
                    )
                nested.writestr(f"xl/worksheets/sheet{sheet}.xml", xml + data + "</root>")
        with zipfile.ZipFile(path, "w") as book:
            book.writestr("online_retail_II.xlsx", contents.getvalue())
        return
    data = "1,0,3,0\n1,1,4,1\n1,2,5,2\n"
    if profile == "AB":
        path.write_text(data, encoding="utf-8")
    else:
        with zipfile.ZipFile(path, "w") as z:
            if profile == "ML1":
                z.writestr("ml-1m/ratings.dat", data.replace(",", "::"))
            else:
                z.writestr("ml-20m/ratings.csv", "userId,movieId,rating,timestamp\n" + data)


class Checks(unittest.TestCase):
    def test_local_preflight(self):
        from preflight_core import Preflight
        from full_core import acquire
        import json

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = root / "data/mag_verified_cache/fixture"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"sample")
            meta = dict(profiles={"ML1": ["fixture"]}, repack={},
                        files={"fixture": dict(size=6, sha=sha(path))})
            (root / "checked").mkdir()
            (root / "checked/inputs.json").write_text(json.dumps(meta))
            audit = Preflight(root, root, [["test","R01","ML1",str(i)] for i in range(538)])
            audit.check_local()
            self.assertTrue(audit.ready())
            rid = audit.record["id"]
            audit.check_local()
            self.assertEqual(audit.record["id"], rid)
            item = audit.record["files"]["data/mag_verified_cache/fixture"]
            item["sha256"] = "0"*64
            self.assertFalse(audit.ready())
            audit.check_local()
            self.assertTrue(audit.ready())
            path.write_bytes(b"damaged")
            self.assertFalse(audit.ready())
            audit.check_local()
            self.assertEqual(audit.snapshot()["state"], "PARTIAL")
            with self.assertRaisesRegex(RuntimeError, "LOCAL_SOURCE_MISSING"):
                acquire(root, {"file":"lost.zip"}, None, lambda:False, lambda n:None)

    def test_sources(self):
        for profile in FILES:
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                path = root / "data/mag_verified_cache" / FILES[profile]
                path.parent.mkdir(parents=True)
                create(path, profile)
                args = (
                    root,
                    profile,
                    dict(rows=3, end=3, sha256=sha(path)),
                    dict(validation_cut=1, validation_end=2, final_cut=2, final_end=3),
                )
                with self.assertRaises(InterruptedError):
                    prepare(*args, lambda: True)
                receipt = prepare(*args, lambda: False)
                self.assertEqual(receipt, prepare(*args, lambda: False))
                self.assertEqual(receipt["counts"], [1, 1, 1])
                past = list(registered_event_rows(root, receipt["validation_events"]))
                self.assertEqual([x[-1] for x in past], [int(profile in ("GO", "OR")), 1])
                truth = list(registered_event_rows(root, receipt["truth"]))
                self.assertEqual(receipt["expected_truth_sha"], digest(truth))
                self.assertEqual(truth[0][0], 2)
                (root / receipt["truth"]["path"]).write_bytes(b"changed")
                with self.assertRaisesRegex(RuntimeError, "R01_SPLIT_CHANGED"):
                    prepare(*args, lambda: False)

    def test_receipt(self):
        row = dict(
            component_profile="R01_LIBRARY_FOUR",
            commit="sha",
            manifest_sha256="sum",
            runtime_signature="env",
            status="PASS_NATIVE_COMPONENTS",
            exit=0,
            child_exit=0,
            mode="NATIVE_WINDOWS",
            source_unchanged=True,
            isolated_copy_cleanup="COMPLETE",
            completed_controls=[dict(path=n, exit=0) for n in LIBRARY_CHECKS],
            component_methods=["NeuMF", "RecVAE", "DiffRec", "NGCF"],
            runtime=dict(recbole="1.2.1", platform="Windows"),
        )
        self.assertTrue(matches(row, "sha", "sum", "env"))
        for k in row:
            altered = dict(row)
            del altered[k]
            self.assertFalse(matches(altered, "sha", "sum", "env"))


if __name__ == "__main__":
    unittest.main()
