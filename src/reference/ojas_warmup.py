import torch


class OjaRef:
    # Per-class principal direction via Oja's streaming PCA rule.
    # Finds the top eigenvector of the class-k gradient covariance matrix online.
    # More robust than running mean: captures the most CONSISTENT direction
    # across class-k samples rather than the average.

    def __init__(self, num_classes, dim):
        self._v = []
        for _ in range(num_classes):
            v = torch.randn(dim)
            self._v.append(v / v.norm())
        self._n = [0] * num_classes

    def update(self, gi, k):
        self._n[k] += 1
        g   = gi.cpu()
        v   = self._v[k]
        eta = 1.0 / (self._n[k] ** 0.5)   # decaying lr: 1/√t
        # Oja's rule: v ← normalize(v + η·(v·g)·g)
        dot          = torch.dot(v, g)
        v            = v + eta * dot * g
        self._v[k]   = v / v.norm()

    def direction(self, k):
        return self._v[k]

    def ready(self, k):
        return self._n[k] > 0
