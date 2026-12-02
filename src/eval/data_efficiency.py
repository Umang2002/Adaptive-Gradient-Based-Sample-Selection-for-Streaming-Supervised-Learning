def efficiency_curve(eval_steps, eval_accs):
    # returns (samples_seen, test_acc) pairs — richer analysis added in later phases
    return list(zip(eval_steps, eval_accs))
