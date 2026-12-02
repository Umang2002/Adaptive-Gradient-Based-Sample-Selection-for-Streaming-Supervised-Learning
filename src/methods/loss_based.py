def loss_score(loss_val, reject_high=True):
    # reject_high=True: score = -loss (reject high-loss = reject noisy samples)
    # reject_high=False: score = loss  (accept high-loss = curriculum learning)
    return -loss_val if reject_high else loss_val
