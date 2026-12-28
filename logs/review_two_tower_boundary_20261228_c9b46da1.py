"""Independent narrow normalization Jacobian and L2-scope controls."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root.parent / 'f04_neural_torch28_cpu'),
               str(root.parent / 'ease_probe_scipy115'),
               str(root / 'MAG_REAL/scripts'), str(root / 'scripts')]
import numpy as np
import scipy
import torch
import r01_two_tower as adapter
from check_r01_two_tower import control_parameters

print('PURPOSE: independent Two-Tower normalization boundary and unsampled L2 review')
print('VERSIONS', np.__version__, scipy.__version__, torch.__version__)
p = dict(control_parameters(), normalization_epsilon=0.2)
model = adapter._make_model(torch, (5, 7), p)
with torch.no_grad():
    for parameter in model.parameters():
        parameter.zero_()
cases = 0
for tower in (model.user, model.item):
    for raw in (np.array([.03, .04, 0.]), np.array([.3, .4, 0.]), np.zeros(3)):
        with torch.no_grad():
            tower.layers[-1].bias.copy_(torch.from_numpy(raw))
        output = tower(torch.tensor([0], dtype=torch.int64))[0]
        jacobian = np.stack([torch.autograd.grad(output[j], tower.layers[-1].bias,
                            retain_graph=True)[0].numpy() for j in range(len(raw))])
        norm = np.linalg.norm(raw)
        expected = (np.eye(3) / norm - np.outer(raw, raw) / norm**3
                    if norm > p['normalization_epsilon'] else np.eye(3) / p['normalization_epsilon'])
        np.testing.assert_allclose(output.detach().numpy(), raw / max(norm, p['normalization_epsilon']),
                                   atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(jacobian, expected, atol=1e-14, rtol=1e-14)
        cases += 1
print('PASS independent normalization Jacobians, cases=', cases)

model = adapter._make_model(torch, (5, 7), p)
with torch.no_grad():
    for index, parameter in enumerate(model.parameters()):
        parameter.copy_(torch.linspace(.03 + index * .01, .31 + index * .01,
                        parameter.numel(), dtype=parameter.dtype).reshape(parameter.shape))
batch = tuple(torch.tensor(values, dtype=torch.int64) for values in ([0, 1], [0, 1], [2, 3]))
loss = adapter._objective(torch, model, batch, p)
loss.backward()
for table, row in ((model.user.lookup.weight, 4), (model.item.lookup.weight, 6)):
    torch.testing.assert_close(table.grad[row], p['l2'] * table[row], rtol=1e-14, atol=1e-14)
    assert table.grad[row].abs().sum().item() > 0
print('PASS all-parameter L2 gradients on unsampled user and cold item rows')
print('STATUS: PASS_COMPONENT_ONLY; no training rerun, qualification or Windows acceptance')
