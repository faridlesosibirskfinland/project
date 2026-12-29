"""No playlist data, credentials, uploads or evaluation against hidden labels."""

from pathlib import Path
import json
import tempfile
import unittest
from study_inventory import CODE
from mpd_contract import inspect_local, queries, verify_rankings


def uri(i):
    return "spotify:track:" + str(i).zfill(22)


class Checks(unittest.TestCase):
    def test_strata(self):
        self.assertTrue((CODE / "mpd_contract.py").is_file())
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "data/manual/MP/challenge_set.json"
            self.assertEqual(inspect_local(work)["query_status"], "MISSING")
            path.parent.mkdir(parents=True)
            data = dict(
                pid=1,
                num_samples=5,
                num_tracks=7,
                num_holdouts=2,
                tracks=[dict(pos=i, track_uri=uri(i)) for i in reversed(range(5))],
            )
            random = dict(data, pid=3, tracks=[dict(pos=i, track_uri=uri(i)) for i in range(1, 6)])
            path.write_text(json.dumps(dict(playlists=[data, dict(data, pid=2, name="x"), random])))
            facts = inspect_local(work)
            self.assertEqual((facts["with_title"], facts["without_title"]), (1, 1))
            self.assertEqual(facts["hidden_evaluator"], "UNVERIFIED")
            selected = queries(path)
            self.assertEqual(selected[1][1][0], uri(0))
            catalog = set(map(uri, range(505)))
            good = list(map(uri, range(5, 505)))
            verify_rankings([(1, good), (2, good)], selected, catalog)
            for bad in [good[1:], good[1:] + [uri(6)], good[1:] + [uri(2)], good[1:] + [uri(600)]]:
                with self.assertRaises(RuntimeError):
                    verify_rankings([(1, bad), (2, good)], selected, catalog)
            with self.assertRaisesRegex(RuntimeError, "MISSING"):
                verify_rankings([(1, good)], selected, catalog)
            path.write_text(json.dumps(dict(playlists=[data, data])))
            self.assertEqual(inspect_local(work)["query_status"], "INVALID")


if __name__ == "__main__":
    unittest.main(verbosity=2)
