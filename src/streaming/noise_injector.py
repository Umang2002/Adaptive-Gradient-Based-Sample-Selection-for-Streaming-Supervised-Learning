import numpy as np
import torch


class NoiseInjector:
    def __init__(self, rate, model, dataset, device, num_classes=10, seed=42):
        self._map = {}
        if rate <= 0:
            return
        rng = np.random.default_rng(seed)
        n = len(dataset)
        noisy_idx = rng.choice(n, size=int(rate * n), replace=False)

        # TracIn protocol: highest-scoring wrong class per model at init time
        model.eval()
        with torch.no_grad():
            for idx in noisy_idx:
                x, y_true = dataset[int(idx)]
                logits = model(x.unsqueeze(0).to(device)).squeeze(0).clone()
                logits[y_true] = -float('inf')
                self._map[int(idx)] = logits.argmax().item()
        model.train()

    def inject(self, idx, y):
        if idx in self._map:
            return self._map[idx], True
        return y, False

    @property
    def n_noisy(self):
        return len(self._map)
