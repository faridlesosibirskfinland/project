"""Plain SGD with a single global norm across dense and sparse parameters."""

import torch as T
from boot import need


def use_sparse_updates(model):
    # Keep the original table, initializer, ids and checkpoint format.
    for layer in model.modules():
        if isinstance(layer, T.nn.Embedding):
            layer.sparse = True
    return model


@T.no_grad()
def step(model, learning_rate, clip_norm):
    grads = []
    norms = []
    for parameter in model.parameters():
        grad = parameter.grad
        if grad is None:
            continue
        if grad.is_sparse:
            # Coalescing before the norm is essential when a category repeats.
            grad = grad.coalesce()
            values = grad.values()
        else:
            values = grad
        grads.append((parameter, grad, values))
        norms.append(T.linalg.vector_norm(values))
    norm = T.linalg.vector_norm(T.stack(norms))
    need(T.isfinite(norm).item(), "CTR_NONFINITE_GRADIENT")
    scale = T.clamp(clip_norm / (norm + 1e-6), max=1.0)
    for parameter, grad, values in grads:
        values.mul_(scale)
        parameter.add_(grad, alpha=-learning_rate)
    return norm.item()
