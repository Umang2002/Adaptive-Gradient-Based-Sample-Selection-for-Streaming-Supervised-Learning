import torch


def last_layer_grad(model):
    # last-layer weight gradient, TracIn protocol
    g = model.fc.weight.grad
    if g is None:
        return torch.zeros(model.fc.weight.numel())
    return g.detach().clone().flatten()
