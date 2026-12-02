import numpy as np


def recovery_at_top_k(scores, is_mislabelled, k_frac=0.20):
    if not any(is_mislabelled):
        return 0.0
    s   = np.array(scores, dtype=float)
    mis = np.array(is_mislabelled, dtype=bool)
    # bottom-k by score = samples we'd reject = suspected bad samples
    k   = max(1, int(k_frac * len(s)))
    bottom_k = np.argsort(s)[:k]
    return float(mis[bottom_k].mean())
