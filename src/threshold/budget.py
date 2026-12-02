import numpy as np
from collections import deque


class ReservoirBudget:
    def __init__(self, budget=0.5, K=2000):
        self.budget = budget
        self._buf   = deque(maxlen=K)   # rolling window of last K scores

    def update(self, score):
        self._buf.append(score)

    def should_accept(self, score):
        if len(self._buf) < 10:
            return True
        # accept top `budget` fraction → reject bottom (1-budget) fraction
        tau = np.percentile(self._buf, (1.0 - self.budget) * 100)
        return score > tau
