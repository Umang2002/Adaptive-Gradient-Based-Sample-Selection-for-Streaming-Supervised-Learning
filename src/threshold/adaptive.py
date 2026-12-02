import numpy as np
from collections import deque


class AdaptiveThreshold:
    # tau_t = mu + beta*sigma over rolling window — loose early, strict later, no budget/horizon
    def __init__(self, beta=0.5, K=2000):
        self.beta = beta   # strictness: higher beta -> stricter accept
        self._buf = deque(maxlen=K)

    def update(self, score):
        self._buf.append(score)

    def should_accept(self, score):
        if len(self._buf) < 10:
            return True
        tau = np.mean(self._buf) + self.beta * np.std(self._buf)
        return score > tau
