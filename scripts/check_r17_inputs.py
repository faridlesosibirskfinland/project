"""Cross-domain control. Never join separate users by ordinal."""

from dataclasses import replace
from pathlib import Path
import json
import tempfile
import unittest
from check_conet_core import config, CoNet
from r17_inputs import history, joint_batch
from boot import sha


class Join(unittest.TestCase):
    def test_exact_identity(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "checked").mkdir()
            folder = root / "data/mag_verified_cache"
            folder.mkdir(parents=True)
            pins = {}
            for name, rows in (
                ("AB.csv", "B,I,5,1\nA,J,2,2\nX,S,4,3\nA,late,5,4\n"),
                ("AS.csv", "A,K,4,2\nB,L,2,1\nX,S,4,3\nY,new,5,4\n"),
            ):
                path = folder / name
                path.write_bytes(rows.encode())
                pins[name] = dict(size=path.stat().st_size, sha=sha(path))
            (root / "checked/inputs.json").write_text(json.dumps(dict(files=pins)))
            for profile in ("CD", "DC"):
                with history(root, profile, 4, lambda: False) as (db, counts):
                    self.assertEqual(
                        (counts["users"], counts["shared"], counts["duplicate_items"]), (3, 3, 1)
                    )
                    self.assertEqual(db.execute("SELECT MAX(stamp) FROM events").fetchone()[0], 3)
                    for pair in [(1, 4), (3, 6), (4, 1)]:
                        with self.assertRaisesRegex(RuntimeError, "R17_UNMATCHED_PAIR"):
                            joint_batch(db, [pair], 4)
                    batch = joint_batch(db, [(1, 5), (2, 4)], 4)
                    model = CoNet(replace(config(), items_b=3))
                    self.assertTrue((batch.users_a == batch.users_b).all())
                    model.train_step(batch, mode="joint")
                    output = model.predict("b", batch.users_b, batch.items_b)
                    self.assertTrue(((0 <= output) & (output <= 1)).all())
            (folder / "AB.csv").write_bytes(b"bad")
            with self.assertRaisesRegex(RuntimeError, "R17_SOURCE"), history(root, "CD", 4, lambda: False):
                self.fail()


if __name__ == "__main__":
    unittest.main()
