"""Prepare isolated CPU PyTorch for small local F04 controls only."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

root = Path(__file__).resolve().parents[1]
workspace = root.parent
source = root / "logs/f04_neural_primary_20261228T071946Z_ac91fb8f"
cache = workspace / "f04_neural_primary_20261228T071946Z_ac91fb8f"
if source.exists():
    if cache.exists():
        raise RuntimeError("PRIMARY_CACHE_ALREADY_EXISTS")
    shutil.move(str(source), str(cache))
records = []
for path in sorted(cache.iterdir()):
    records.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size))
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
receipt = root / "logs" / ("f04_neural_primary_cache_" + stamp + ".json")
receipt.write_text(json.dumps(dict(purpose="Primary implementation read-only cache outside the shipped repository",
    files=records, note="Original source-fetch log preserves exact URLs and commit hashes; LightGCN root LICENSE returned HTTP404. No external implementation code will be copied into production."),
    ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("PRIMARY_RECEIPT", receipt.relative_to(root))
for name in ("filelock", "typing_extensions", "sympy", "networkx", "jinja2", "fsspec"):
    try:
        print("LOCAL_PACKAGE", name, importlib.metadata.version(name))
    except importlib.metadata.PackageNotFoundError:
        print("LOCAL_PACKAGE", name, "NOT_INSTALLED")
target = workspace / "f04_neural_torch28_cpu"
print("PURPOSE: isolated torch2.8.0+cpu for synthetic F04 component controls; no student installation")
print("TARGET", target)
print("FREE_BYTES", shutil.disk_usage(workspace).free)
command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-deps",
    "--target", str(target), "--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.8.0+cpu"]
print("COMMAND", " ".join(command), flush=True)
subprocess.run(command, check=True)
sys.path.insert(0, str(target))
import torch
print("TORCH_VERSION", torch.__version__)
print("TORCH_CPU_TENSOR", torch.tensor([1.0, 2.0], device="cpu").sum().item())
print("STATUS: PASS")
