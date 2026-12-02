import torch


class ParamUpdatesRef:
    def __init__(self, dim):
        self._sum = torch.zeros(dim)
        self._n   = 0

    def update(self, delta_w):
        self._sum += delta_w.cpu()
        self._n   += 1

    @property
    def direction(self):
        if self._n == 0:
            return None
        return self._sum / self._n

    @property
    def ready(self):
        return self._n > 0
