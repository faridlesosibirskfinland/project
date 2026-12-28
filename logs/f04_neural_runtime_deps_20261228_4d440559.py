"""Install the existing release's small PyTorch support dependencies in a local test target."""
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
target = root.parent / "f04_neural_torch28_cpu"
wanted = {"filelock", "typing_extensions", "networkx", "jinja2", "fsspec"}
wheels = json.loads((root / "MAG_REAL/scripts/wheels.json").read_text())
items = [row for row in wheels if row["name"].split("-")[0] in wanted]
assert len(items) == len(wanted)
args = [row["url"] + "#sha256=" + row["sha256"] for row in items]
print("PURPOSE: isolated existing-version runtime support for small F04 controls; no project/student dependency change")
print("PACKAGES:", [row["name"] for row in items], "MarkupSafe==3.0.2")
command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-deps",
    "--target", str(target), "--index-url", "https://pypi.org/simple", *args, "MarkupSafe==3.0.2"]
subprocess.run(command, check=True)
sys.path.insert(0, str(target))
import torch
variable = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
optimizer = torch.optim.Adam([variable], lr=0.01, betas=(0.9, 0.999), eps=1e-8, foreach=False)
variable.square().sum().backward()
optimizer.step()
assert torch.isfinite(variable).all()
print("TORCH_VERSION:", torch.__version__)
print("CPU_ADAM_DEPENDENCIES: PASS")
print("STATUS: PASS")
