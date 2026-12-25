"""Probe packages from a script file, without the Conda python -c pip lookup."""
import importlib, importlib.metadata, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mag_numeric import load_booster

out = dict(ver=list(sys.version_info[:2]), pip=0)
try:
    importlib.metadata.version("pip")
    out["pip"] = 1
except importlib.metadata.PackageNotFoundError:
    pass
for key in ("numpy", "torch", "scipy", "lightgbm"):
    try:
        lib = load_booster() if key == "lightgbm" else importlib.import_module(key)
        out[key] = lib.__version__
    except Exception as exc:
        print("IMPORT_ERROR", key, type(exc).__name__)
print("PYREADY=" + json.dumps(out))
