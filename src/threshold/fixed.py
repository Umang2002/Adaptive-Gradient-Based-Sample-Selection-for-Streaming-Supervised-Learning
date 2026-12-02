import numpy as np


class FixedThreshold:
    # calibrate tau from the warmup score distribution, then freeze — never adapts
    def __init__(self, budget=0.5, warmup=200):
        self.budget = budget
        self.warmup = warmup
        self._buf   = []
        self.tau    = None

    def update(self, score):
        if self.tau is None:
            self._buf.append(score)

    def should_accept(self, score):
        if self.tau is None:
            if len(self._buf) >= self.warmup:
                self.tau = np.percentile(self._buf, (1.0 - self.budget) * 100)  # freeze once
                self._buf = []
            else:
                return True
        return score > self.tau
