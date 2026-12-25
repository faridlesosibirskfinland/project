"""Offline negative checks for optional downloads."""

import io, sys, tempfile, unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(root / p)
    for p in ("MAG_REAL/scripts", "checked/scripts", "scripts", "MAG_Handoff/app")
]
from prepare52 import prepare, NAMES
from kuai_trace import response_class
from queue_real import Suspended


class BadNetwork:
    def connect(self, *args):
        f = io.BytesIO(b"wrong")
        f.status = 200
        return f


class Guards(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manual = self.root / "data/manual/MP"
        self.manual.mkdir(parents=True)

    def run_mp(self, check=lambda: None):
        return prepare(self.root, "MP", BadNetwork(), None, check, lambda *a: None)

    def test_bad_content(self):
        with self.assertRaisesRegex(RuntimeError, "SOURCE_SHA256"):
            self.run_mp()
        self.assertFalse(any((self.root / "data/verified52").iterdir()))

    def test_cancel(self):
        def stop():
            raise Suspended()

        with self.assertRaises(Suspended):
            self.run_mp(stop)
        self.assertFalse(any((self.root / "data/verified52").iterdir()))

    def test_manual(self):
        (self.manual / NAMES["MP"][0]).write_bytes(b"manual")
        self.assertEqual(self.run_mp(), "MANUAL")

    def test_model_pin(self):
        (self.root / "general.py.src").write_bytes(b"invalid")
        with self.assertRaisesRegex(RuntimeError, "MODEL_PIN"):
            response_class(self.root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
