"""R02 LF/KGAT file readers, disjoint masks and all eight actual fit paths on tiny inputs."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import zipfile
import unittest
from check_full_study_executor import PLAN, validation, result, SIGNATURE, ROOT
from full_study_release import r02_factory
from executor_core import freeze
from thesis import Study, read, encode, digest, sha
from final_evaluator import FinalEvaluator, seal
from r02_sources import prepare, FOLDS, DOMAINS
from study_proposal import grids
from study_masks import whole, temporal, basket, next_groups


def go():
    return False


def source(root, profile, duplicate=False):
    base = root / "data/mag_verified_cache"
    base.mkdir(exist_ok=True, parents=True)
    (root / "checked").mkdir(exist_ok=True)
    path = base / ("LF.zip" if profile == "LF" else "KG.zip")
    with zipfile.ZipFile(path, "w") as z:
        if profile == "LF":
            z.writestr(
                "lastfm/user_artists.dat",
                "userID\tartistID\tweight\n"
                + "".join(f"{u}\t{(u + j) % 21}\t1\n" for u in range(24) for j in range(10)),
            )
        else:
            name = "data/" + DOMAINS[profile] + "/"
            z.writestr(
                name + "train.txt",
                "".join(
                    str(u) + " " + " ".join(str((u + j) % 21) for j in range(10)) + "\n" for u in range(24)
                ),
            )
            z.writestr(
                name + "test.txt", "".join(f"{u} {(u + (0 if duplicate else 12)) % 21}\n" for u in range(24))
            )
    (root / "checked/inputs.json").write_text(
        json.dumps(dict(files={path.name: dict(sha=sha(path), size=path.stat().st_size)}))
    )


class Static(unittest.TestCase):
    def test_repeated_kl(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            source(root, "KL")
            path = root / "data/mag_verified_cache/KG.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("last-fm/train.txt", "".join(f"{u} 0 1 1 2 3\n" for u in range(10)))
                z.writestr("last-fm/test.txt", "0 1 4 4\n")
            (root / "checked/inputs.json").write_text(
                json.dumps(dict(files={path.name: dict(sha=sha(path), size=path.stat().st_size)}))
            )
            preview = prepare(root, "KL", go, overlap_policy="unseen_provider_test")
            self.assertEqual(preview["overlap"], 1)
            self.assertEqual(preview["duplicate_counts"], [10, 1])
            self.assertEqual(json.loads((root / preview["truth"]["path"]).read_text()), [2, 0, 4, 1])
            with self.assertRaisesRegex(RuntimeError, "STATIC_TRAIN_TEST_OVERLAP"):
                prepare(root, "KL", go)

    def test_partitions(self):
        for profile in ("LF", *DOMAINS):
            with tempfile.TemporaryDirectory() as work:
                root = Path(work)
                source(root, profile)
                with self.assertRaises(InterruptedError):
                    prepare(root, profile, lambda: True)
                r = prepare(root, profile, go)
                self.assertEqual(r, prepare(root, profile, go))
                cached = lambda role, root=root, r=r: [
                    json.loads(line) for line in (root / r[role]["path"]).read_text().splitlines()
                ]
                a = cached("validation_events")
                b = cached("truth")
                self.assertEqual({x[0] for x in a}, {0, 1})
                self.assertEqual({x[0] for x in b}, {2})
                self.assertFalse({tuple(x[1:3]) for x in a} & {tuple(x[1:3]) for x in b})
                if profile == "LF":
                    self.assertEqual(r["counts"], [192, 24, 24])
                else:
                    self.assertEqual(b, [[2, u, (u + 12) % 21, 1] for u in range(24)])
                    source(root, profile, True)
                    with self.assertRaisesRegex(RuntimeError, "STATIC_TRAIN_TEST_OVERLAP"):
                        prepare(root, profile, go)

    def test_masks(self):
        labels, info = temporal(list(range(15)) + [16, 16, 16, 19, 19])
        self.assertEqual(info, dict(cuts=[16, 19], counts=[15, 3, 2]))
        self.assertEqual(labels.tolist(), [0] * 15 + [1] * 3 + [2] * 2)
        with self.assertRaises(RuntimeError):
            temporal([1] * 20)
        pairs = whole(list(range(10)) * 2)
        self.assertEqual(pairs[:10].tolist(), pairs[10:].tolist())
        for n in (2, 3, 6):
            a, b = basket(range(n), 123)
            self.assertEqual(len(b), n // 2)
            self.assertEqual(sorted(a + b), list(range(n)))
            self.assertEqual((a, b), basket(reversed(range(n)), 123))
        self.assertEqual(list(next_groups([(1, 4, 2), (1, 1, 1), (1, 3, 2)])), [(1, 2, ((1,),), (3, 4))])

    def test_fit(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            state = root / "state"
            state.mkdir()
            q = Study(state, read(ROOT / "checked/scope.json"), {})
            profile = "LF"
            source(root, profile)
            receipt = prepare(root, profile, go)
            key = ["R02", profile]
            methods = [j[3] for j in PLAN if j[0] == "test" and j[1:3] == key]
            chosen = {}
            for name in methods:
                params = deepcopy(next(iter(grids()[name].values())))
                for k, v in (
                    ("k", 5),
                    ("steps", 2),
                    ("rank", 4),
                    ("epochs", 1),
                    ("batch_size", 8),
                    ("samples_per_epoch", 64),
                ):
                    if k in params:
                        params[k] = v
                chosen[name] = {"trial": params}
            settings = dict(
                profile=profile,
                **FOLDS,
                k=10,
                grids=chosen,
                expected_truth_sha=receipt["expected_truth_sha"],
                validation_seeds={m: 17 for m in methods},
                final_seeds={m: [17] for m in methods},
                resources=dict(
                    max_events=500, max_users=100, max_items=100, max_seconds=300, max_bytes=2**29
                ),
                analysis=dict(baseline="MostPopular", contrasts=methods[1:], draws=100, seed=17, alpha=0.05),
            )
            spec = {k: receipt[k] for k in ("validation_events", "final_training", "truth")}
            block = r02_factory(
                root,
                state,
                dict(spec, settings=settings),
                plan=PLAN,
                signature=SIGNATURE,
                history_path=state / "thesis.sqlite3",
            )
            ev = FinalEvaluator(state, {tuple(key): block}, PLAN, SIGNATURE)
            split = block.prepare("run", go)
            fixtures = []
            for job in PLAN[:606]:
                if job[0] == "split":
                    body = split if job[1:] == key else {"control": True}
                elif job[1:3] == key:
                    body = ev.validate_trial_set("run", job[1:], chosen[job[3]], split, go)
                    self.assertEqual(body["trials"][0]["status"], "OK", body["trials"])
                else:
                    body = validation(job[1:])
                fixtures.append(result(job, body, "run"))
            frozen = freeze(PLAN, [r["body"] for r in fixtures[68:]], SIGNATURE)
            fixtures.append(result(["freeze"], frozen, "run"))
            with q.db() as db:
                db.execute("INSERT INTO progress VALUES('run',607)")
                for i, item in enumerate(fixtures):
                    payload = encode(item)
                    db.execute(
                        "INSERT INTO results VALUES(?,?,?,?)",
                        ("run", i, payload, digest(["run", i, PLAN[i], payload])),
                    )
            seal(state / "seals" / digest(["run", SIGNATURE]) / "freeze.json", frozen)
            outputs = [ev.evaluate("run", [*key, m], "trial", digest(frozen), go) for m in methods]
            report = block.analyze(outputs, go)
            self.assertFalse(report["confirmatory"])
            self.assertEqual(set(report["quality"]), set(methods))
            self.assertEqual(len(report["quality"]), 8)
            print("PASS R02/LF real methods, fixture inputs and other queue dependencies", methods)


if __name__ == "__main__":
    unittest.main(verbosity=2)
