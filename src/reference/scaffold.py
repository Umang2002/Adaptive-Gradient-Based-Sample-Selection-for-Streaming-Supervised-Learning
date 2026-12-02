import torch


class ScaffoldRef:
    # Per-class control variates — streaming SCAFFOLD adaptation.
    # Each class k has its own variate c[k] = online mean of accepted class-k gradients.
    # Eliminates cross-class gradient averaging (root cause of Phase 5 0% recovery).

    def __init__(self, num_classes, dim):
        self._c = [torch.zeros(dim) for _ in range(num_classes)]
        self._n = [0] * num_classes

    def update(self, gi, k):
        self._n[k] += 1
        self._c[k] = self._c[k] + (gi.cpu() - self._c[k]) / self._n[k]

    def direction(self, k):
        return self._c[k]

    @property
    def global_direction(self):
        # mean of all active per-class variates
        active = [c for c, n in zip(self._c, self._n) if n > 0]
        if not active:
            return None
        return torch.stack(active).mean(0)

    def corrected(self, gi, k):
        # SCAFFOLD drift correction: g_corr = gi - c[k] + c_global
        gd = self.global_direction
        if gd is None:
            return gi.cpu()
        return gi.cpu() - self._c[k] + gd

    def ready(self, k):
        return self._n[k] > 0

    @property
    def ready_any(self):
        return any(n > 0 for n in self._n)


class ScaffoldOptionII:
    # Karimireddy Option II — c_k from parameter drift Δθ/η, not raw gradient.
    # Paper's cheap variant: no extra gradient pass at the server model.
    def __init__(self, num_classes, dim, eta):
        self.eta = eta
        self._c  = [torch.zeros(dim) for _ in range(num_classes)]
        self._n  = [0] * num_classes

    def update(self, delta_w, k):
        self._n[k] += 1
        dc = delta_w.cpu() / self.eta
        self._c[k] = self._c[k] + (dc - self._c[k]) / self._n[k]

    def direction(self, k):
        return self._c[k]

    def ready(self, k):
        return self._n[k] > 0

    @property
    def global_direction(self):
        active = [c for c, n in zip(self._c, self._n) if n > 0]
        return torch.stack(active).mean(0) if active else None


class ScaffoldEMA:
    # Single global variate, paper-style damping: c ← c + α(g/η - c).
    # scaffold_global_raw used an undamped running mean and diverged; this adds α.
    def __init__(self, eta=0.001, alpha=0.1):
        self.eta   = eta
        self.alpha = alpha
        self.c     = None

    def update(self, gi):
        g = gi.cpu() / self.eta
        self.c = g.clone() if self.c is None else self.c + self.alpha * (g - self.c)

    @property
    def direction(self):
        return self.c

    @property
    def ready(self):
        return self.c is not None


class ScaffoldRound:
    # Per-class variate, c_global frozen between "communication rounds" —
    # refreshed every round_len accepts instead of on every single accept.
    def __init__(self, num_classes, dim, round_len=200):
        self._c        = [torch.zeros(dim) for _ in range(num_classes)]
        self._n        = [0] * num_classes
        self.round_len = round_len
        self._accepts  = 0
        self._c_global = None

    def update(self, gi, k):
        self._n[k] += 1
        self._c[k] = self._c[k] + (gi.cpu() - self._c[k]) / self._n[k]
        self._accepts += 1
        if self._accepts % self.round_len == 0:
            active = [c for c, n in zip(self._c, self._n) if n > 0]
            self._c_global = torch.stack(active).mean(0) if active else None

    def direction(self, k):
        return self._c[k]

    def ready(self, k):
        return self._n[k] > 0

    @property
    def global_direction(self):
        return self._c_global

    def corrected(self, gi, k):
        if self._c_global is None:
            return gi.cpu()
        return gi.cpu() - self._c[k] + self._c_global


class WelfordVar:
    # online diagonal variance, Welford's algorithm — O(dim) memory, O(dim)/step
    # tied across classes (pooled) — full per-class covariance is O(dim^2), infeasible
    def __init__(self, dim):
        self.mean = torch.zeros(dim); self.M2 = torch.zeros(dim); self.n = 0

    def update(self, x):
        self.n += 1
        d = x - self.mean
        self.mean = self.mean + d / self.n
        self.M2   = self.M2 + d * (x - self.mean)

    @property
    def var(self):
        return self.M2 / max(self.n - 1, 1)


class TwoTimescaleRef:
    # V3 drift_conflict variant: two per-class EMAs, fast tracks current regime,
    # slow tracks long-run trend — their difference is the class's own drift,
    # self-contained (doesn't need c_global / other classes to be well-estimated)
    def __init__(self, num_classes, dim, m_fast, m_slow):
        self.m_fast, self.m_slow = m_fast, m_slow
        self._fast = [torch.zeros(dim) for _ in range(num_classes)]
        self._slow = [torch.zeros(dim) for _ in range(num_classes)]
        self._n    = [0] * num_classes

    def update(self, gi, k):
        self._n[k] += 1
        g = gi.cpu()
        if self._n[k] == 1:
            self._fast[k] = g.clone(); self._slow[k] = g.clone()
        else:
            self._fast[k] = (1 - self.m_fast) * self._fast[k] + self.m_fast * g
            self._slow[k] = (1 - self.m_slow) * self._slow[k] + self.m_slow * g

    def fast(self, k):
        return self._fast[k]

    def drift(self, k):
        return self._fast[k] - self._slow[k]

    def ready(self, k):
        return self._n[k] > 0
