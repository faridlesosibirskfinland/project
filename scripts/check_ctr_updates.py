"""Equivalence to clipped dense SGD, with repeated IDs, numerical fields and interrupted state."""

from copy import deepcopy
from study_inventory import ROOT, read
import torch as T
from heldout import Ads
from ctr_step import use_sparse_updates, step

T.set_num_threads(1)
T.manual_seed(17)
methods = read(ROOT / "project/STUDY_PROPOSAL.json")["X05"]["CR"]["grids"]
for method, grid in methods.items():
    if "epochs" not in next(iter(grid.values())):
        continue
    for params in grid.values():
        reference = Ads(method, 64, 5, params["rank"])
        sparse = use_sparse_updates(deepcopy(reference))
        for loop in range(3):
            ids = T.tensor([[1, 4, 8, 12, 16], [1, 5, 8, 12, 16], [2, 4, 8, 12, 16], [1, 4, 8, 12, 16]])
            values = T.ones_like(ids, dtype=T.float32)
            values[:, -2:] = T.tensor([[1.0, -2.0], [0.0, 1.0], [2.0, 0.0], [-1.0, 2.0]])
            y = T.tensor([1.0, 0.0, 1.0, 0.0])
            cap = 0.01 if loop == 0 else params["clip_norm"]
            for model in (reference, sparse):
                model.zero_grad(set_to_none=True)
                T.nn.functional.binary_cross_entropy_with_logits(model(ids, values), y).backward()
            assert sparse.linear.weight.grad.is_sparse
            norm = T.nn.utils.clip_grad_norm_(reference.parameters(), cap, error_if_nonfinite=True)
            with T.no_grad():
                for p in reference.parameters():
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-params["lr"])
            actual = step(sparse, params["lr"], cap)
            assert abs(actual - norm.item()) < 1.0e-5
            for p, q in zip(reference.parameters(), sparse.parameters(), strict=True):
                T.testing.assert_close(p, q, rtol=1.0e-5, atol=2.0e-7)
            if loop == 1:
                restored = use_sparse_updates(Ads(method, 64, 5, params["rank"]))
                restored.load_state_dict(sparse.state_dict(), strict=True)
                sparse = restored
    print("PASS", method, "both candidates, repeated features, clipped and unclipped steps, reload")
