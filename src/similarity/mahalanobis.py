EPS = 1e-4


def mahalanobis(a, b, var):
    d = a - b.to(a.device)
    std = (var.sqrt() + EPS).to(a.device)
    return -(d / std).norm().item()
