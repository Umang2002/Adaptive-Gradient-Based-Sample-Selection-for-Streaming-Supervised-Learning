import torch.nn.functional as F


def cosine_sim(a, b):
    return F.cosine_similarity(a.unsqueeze(0), b.to(a.device).unsqueeze(0)).item()
