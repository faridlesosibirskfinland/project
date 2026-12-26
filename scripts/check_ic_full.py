from pathlib import Path
import sys

sys.path[:0] = [
    str(Path(n).resolve())
    for n in ("MAG_REAL/scripts", "MAG_Handoff/app", "checked/scripts", "scripts")
]
from boot import sha, need
from basket_core import build, histories

path = Path("data/full/IC.zip")
need(
    sha(path) == "c347cd7fa301c068ed391c7c77620f0e26e18f65d04cb907b6389c670db03038",
    "SOURCE",
)
idx = build(path, lambda: False)
print("BYTES", sum(a.nbytes for a in idx.values()))
n = orders = total = 0
for u, rows in histories(idx, lambda: False):
    n += 1
    need(u == n and len(rows) >= 2, "USER")
    orders += len(rows)
    total += sum(len(a) for _, _, a in rows)
print("USERS", n, "LABELED_ORDERS", orders, "PRODUCT_LINES", total)
need((n, orders, total) == (206209, 3346083, 33819106), "TOTAL")
