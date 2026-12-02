def grad_norm_score(gi):
    # GraNd baseline: score = ||g||
    return gi.norm().item()
