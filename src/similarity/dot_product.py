def dot_product(a, b):
    return a.dot(b.to(a.device)).item()
