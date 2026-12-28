"""Verify graph adapters under the already prepared student dependency versions."""
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parents[1]
dependency = root.parent / "ease_probe_scipy115"
if not (dependency / "scipy/__init__.py").is_file():
    raise RuntimeError("PREPARED_DEPENDENCY_ENVIRONMENT_MISSING")
sys.path.insert(0, str(dependency))
import numpy
import scipy
assert numpy.__version__ == "2.2.6" and scipy.__version__ == "1.15.3"
print("PURPOSE: first graph-adapter compatibility run under student NumPy/SciPy versions")
print("DEPENDENCIES:", numpy.__version__, scipy.__version__)
path = root / "scripts/check_r01_graph_adapters.py"
sys.argv = [str(path)]
runpy.run_path(str(path), run_name="__main__")
