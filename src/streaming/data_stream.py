import random
import torch


def stream(dataset, noise_injector=None, shuffle_seed=42):
    indices = list(range(len(dataset)))
    random.Random(shuffle_seed).shuffle(indices)
    for idx in indices:
        x, y = dataset[idx]
        x = x.unsqueeze(0)  # (1, C, H, W)
        if noise_injector is not None:
            y, is_mis = noise_injector.inject(idx, y)
        else:
            is_mis = False
        yield x, torch.tensor([y]), is_mis, idx
