from src.similarity.cosine import cosine_sim


def combined_score(gi, ref):
    # score = ||g|| * (1 + cosine(g, ref)) / 2
    # cosine rescaled to [0,1] — fixes bimodal distribution from Phase 1
    norm = gi.norm().item()
    if ref is None or ref.norm().item() < 1e-8:
        return norm   # fall back to grad norm during warmup
    sim = (1.0 + cosine_sim(gi, ref)) / 2.0   # [0, 1]
    return norm * sim


def alignment_score(gi, ref):
    # direction only, no magnitude — ablation for combined
    if ref is None or ref.norm().item() < 1e-8:
        return 0.5   # neutral during warmup
    return (1.0 + cosine_sim(gi, ref)) / 2.0
