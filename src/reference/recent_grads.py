import torch
from collections import deque


class RecentKRef:
    def __init__(self, K=50):
        self.K    = K
        self._buf = deque(maxlen=K)

    def update(self, gi):
        self._buf.append(gi.cpu())

    @property
    def direction(self):
        if not self._buf:
            return None
        return torch.stack(list(self._buf)).mean(0)

    @property
    def ready(self):
        return len(self._buf) > 0
