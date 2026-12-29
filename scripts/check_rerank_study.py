"""Small common-candidate integration using the real R01 data store and R21 pipe."""

from check_r01_registered_storage import RegisteredStorage, GO
from check_r01_block import validate
from r21_study import RerankStudy, coverage
from rerank_worker import rerank
from thesis import digest, sha
import zipfile
import unittest


class Checks(unittest.TestCase):
    def test_jaccard(self):
        genre = [{"a", "b"}, {"a"}, {"c"}, set()]
        self.assertEqual(coverage(range(4), genre, {0, 3}), (2.5, 3, 2))
        self.assertEqual(coverage([0, 3], genre, {0, 3}), (0.0, 0, 2))
        self.assertEqual(
            rerank("MMR", {"weight": 0.1}, [0, 1, 2, 3], [1, 0.99, 0.9, 0.98], genre, {1}, 0.9)[:2], [0, 2]
        )
        self.assertEqual(
            rerank("LongTail-xQuAD", {"weight": 0.1}, [0, 1, 2], [1, 0.99, 0.9], genre, {1}, 0.9)[0], 1
        )

    def test_stream(self):
        fixture = RegisteredStorage()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        path = fixture.root / "data/mag_verified_cache/ML1.zip"
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(
                "ml-1m/movies.dat", "".join(f"{i}::movie {i}::genre{i % 2}|drama\n" for i in range(1, 7))
            )
        ref = fixture.block()
        validate(ref, fixture.holder)
        g = {
            "OriginalOrder": {"base": {}},
            "MMR": {"a": {"weight": 0.3}, "b": {"weight": 0.9}},
            "LongTail-xQuAD": {"a": {"weight": 0.4}, "b": {"weight": 0.8}},
        }
        study = RerankStudy(
            fixture.root, fixture.state, dict(profile="ML1", archive_sha256=sha(path), grids=g), ref.signature
        )
        # Production binds R01 and R21 to the same profile. This isolated
        # storage fixture has CONTROL as its profile and a six-movie catalogue.
        study.profile = ref.profile
        study.reference = ref
        from unittest.mock import patch
        from r21_study import metadata

        with patch("r21_study.metadata", lambda path, profile: metadata(path, "ML1")):
            split = study.prepare("control", GO)
            pools = set()
            values = []
            for m, grid in g.items():
                key = [*study.key, m]
                trial = study.validate_trial_set("control", key, grid, split, GO)
                pools.add(trial["pool"])
                choice = max(trial["trials"], key=lambda x: x["value"])["config"]
                outputs = study.predict("control", key, choice, split, fixture.holder["lock"], GO)
                metrics = study.score(outputs, True, GO)
                self.assertEqual(metrics["recall_ceiling"], 1.0)
                self.assertEqual(metrics["eligible"], 5)
                values.append(
                    dict(
                        key=key,
                        run="control",
                        freeze="control",
                        prediction=outputs[1],
                        metrics=metrics,
                        split=digest(split),
                    )
                )
                print("PASS", m, "full denominators, five eligible users and shared ItemKNN", flush=True)
            self.assertEqual(len(pools), 1)
            self.assertEqual(len(study.analyze(values, GO)["paired"]), 2)
            values[0]["prediction"]["top100"] = "changed"
            with self.assertRaises(RuntimeError):
                study.analyze(values, GO)


if __name__ == "__main__":
    unittest.main(defaultTest="Checks")
