def neg_euclidean(a, b):
    return -(a - b.to(a.device)).norm().item()
