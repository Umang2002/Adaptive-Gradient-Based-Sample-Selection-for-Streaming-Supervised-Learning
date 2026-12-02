import torch
import torch.nn.functional as F


def el2n_score(out, y, reject_high=True):
    # EL2N: ||softmax(out) - one_hot(y)||_2 — error L2 norm
    # reject_high=True: score = -el2n (reject high error = reject noisy/hard)
    p  = F.softmax(out.squeeze(0), dim=-1)
    oh = F.one_hot(y.squeeze(), num_classes=p.shape[-1]).float()
    val = (p - oh).norm().item()
    return -val if reject_high else val
