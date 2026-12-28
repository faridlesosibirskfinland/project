"""One affected catalog case; prove explicit SQLite closure before fixture cleanup.

Run with scripts/log_task.sh and --source published/current. Published deliberately
exits 1 for the recorded lifetime defect. Strong references prevent GC from hiding
unclosed connections; the probe itself closes remaining handles only afterward.
No neural tests, scientific computation, source edits, or native-Windows claim.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import types
import uuid
from unittest.mock import patch


PUBLISHED = "49488999e4f2cbd3fe15e0903db3078f323fb960"
TEST_PATH = "scripts/check_r01_catalog_integration.py"
EXECUTOR_PATH = "MAG_REAL/scripts/executor_core.py"
CASE = "test_source_pins_and_interrupted_predictions_preserve_earlier_rows"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("published", "current"), required=True)
    parser.add_argument("--dependency-path", action="append", default=[])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(Path(p).resolve()) for p in args.dependency_path]

    def published(path):
        return subprocess.run(
            ["git", "show", f"{PUBLISHED}:{path}"], cwd=root,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        ).stdout

    old_test = published(TEST_PATH)
    production = (root / EXECUTOR_PATH).read_bytes()
    assert production == published(EXECUTOR_PATH), "production changed since native run"
    source = old_test if args.source == "published" else (root / TEST_PATH).read_bytes()
    module = types.ModuleType("review_published_catalog_lifetime")
    module.__file__ = str(root / TEST_PATH)
    with patch.object(sys, "argv", [module.__file__]):
        exec(compile(source, module.__file__, "exec"), module.__dict__)

    real_connect = sqlite3.connect
    held = []  # Intentional strong references: no GC timing or Linux unlink oracle.

    class ObservedConnection(sqlite3.Connection):
        def __init__(self, *values, **options):
            super().__init__(*values, **options)
            self.explicit_close_calls = 0
            self.explicitly_closed = False

        def close(self):
            self.explicit_close_calls += 1
            result = super().close()
            self.explicitly_closed = True
            return result

    def observed_connect(*values, **options):
        assert "factory" not in options, "unexpected connection factory"
        frame = sys._getframe(1)
        caller = Path(frame.f_code.co_filename).name
        function = frame.f_code.co_name
        line = frame.f_lineno
        del frame
        owner = {"executor_core.py": "production", Path(TEST_PATH).name: "test"}.get(caller)
        assert owner is not None, f"unexpected SQLite caller: {caller}:{function}"
        connection = real_connect(*values, factory=ObservedConnection, **options)
        held.append((connection, dict(owner=owner, function=function, line=line)))
        return connection

    test = module.CatalogIntegration(CASE)
    test.setUp()
    observed = []
    try:
        with patch.object(sqlite3, "connect", observed_connect):
            test.test_source_pins_and_interrupted_predictions_preserve_earlier_rows()
        print("PASS original body assertions: interrupt, resume, prior-row preservation, changed-source refusal")
        for connection, origin in held:
            usable = False
            try:
                cursor = connection.execute("select 1")
            except sqlite3.ProgrammingError:
                pass
            else:
                try:
                    assert cursor.fetchone() == (1,)
                    usable = True
                finally:
                    cursor.close()
            observed.append(dict(origin, explicitly_closed=connection.explicitly_closed,
                explicit_close_calls=connection.explicit_close_calls, still_usable=usable))
        print("BEFORE_TEARDOWN", json.dumps(observed, sort_keys=True))
    finally:
        # Always leave the probe fixture clean, after recording its actual lifetime.
        for connection, _ in held:
            if not connection.explicitly_closed:
                connection.close()
        test.tearDown()

    groups = {}
    for owner in ("test", "production"):
        items = [row for row in observed if row["owner"] == owner]
        groups[owner] = dict(created=len(items),
            explicitly_closed=sum(row["explicitly_closed"] for row in items),
            still_usable=sum(row["still_usable"] for row in items))
    assert groups["production"]["created"] == 3, "expected interrupted/resumed/source-refused calls"
    assert groups["production"]["explicitly_closed"] == 3
    assert groups["production"]["still_usable"] == 0
    assert groups["test"]["created"] >= 3, "lifetime observation was not exercised"
    ok = all(row["explicitly_closed"] and not row["still_usable"] for row in observed)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    receipt = root / "logs" / f"r01_sqlite_lifetime_{args.source}_{stamp}_{uuid.uuid4().hex[:8]}.json"
    result = dict(schema=1, purpose="SQLite lifecycle review of one native-failed catalog test",
        source=args.source, published_commit=PUBLISHED, test_sha256=sha(source),
        executor_sha256=sha(production), original_body_assertions="PASS",
        lifecycle="PASS" if ok else "FAIL_REPRODUCED", groups=groups, connections=observed,
        before_teardown=True, strong_references=True, garbage_collection_used=False,
        production_unchanged_from_native=True, neural_tests_run=False,
        scientific_qualification=False, native_windows=False)
    with receipt.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    print("COUNTS", json.dumps(groups, sort_keys=True))
    print("RECEIPT", receipt.relative_to(root))
    print("LIFECYCLE", result["lifecycle"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
