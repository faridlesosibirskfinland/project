"""Delivery gate: prove four fits do not use omitted optional RecBole tools.

This changes the dependency boundary, not the models or their fixture settings.
Run once through scripts/log_task.sh in the repository root.
"""
import importlib.abc
import importlib.util
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
OMITTED = {"ray", "thop", "tabulate", "plotly", "psutil"}
attempts = set()


class DenyOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".", 1)[0]
        if root in OMITTED:
            attempts.add(fullname)
            raise ModuleNotFoundError("Optional package intentionally absent: " + fullname,
                                      name=fullname)
        return None


assert not any(name.split(".", 1)[0] in OMITTED for name in sys.modules)
finder = DenyOptional()
sys.meta_path.insert(0, finder)
original_find_spec = importlib.util.find_spec


def absent_spec(name, package=None):
    # Optional availability probes return None for an absent top-level package;
    # actual imports still raise ModuleNotFoundError through the finder.
    if name.split(".", 1)[0] in OMITTED:
        attempts.add("availability:" + name)
        return None
    return original_find_spec(name, package)


importlib.util.find_spec = absent_spec
script = ROOT / "scripts/check_r01_library_contract.py"
sys.argv = [str(script), "--dependency-path", str(ROOT.parent / "ease_probe_scipy115"),
    "--dependency-path", str(ROOT.parent / "f04_neural_torch28_cpu"),
    "--dependency-path", str(ROOT.parent / "f04_recbole121_dependencies"),
    "--dependency-path", str(ROOT.parent / "f04_recbole121_probe"),
    "LibraryContract.test_full_catalog_actual_native_scores_and_effective_configuration", "-v"]
print("PURPOSE: four-route delivery with all five omitted optional packages blocked", flush=True)
try:
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as error:
        if error.code not in (None, 0):
            raise
    assert not any(name.split(".", 1)[0] in OMITTED for name in sys.modules)
    print("BLOCKED_OPTIONAL_IMPORT_ATTEMPTS:", sorted(attempts), flush=True)
    print("PASS: four real model fits and cold scores work with omitted packages unavailable", flush=True)
finally:
    importlib.util.find_spec = original_find_spec
    sys.meta_path.remove(finder)
