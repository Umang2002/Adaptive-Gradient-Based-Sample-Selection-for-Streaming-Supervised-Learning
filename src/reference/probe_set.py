import torch
import torch.nn as nn


class ProbeSetRef:
    def __init__(self, model, probe_x, probe_y, device,
                 layer_name='fc', refresh_every=1000):
        self._model         = model
        self._probe_x       = probe_x.to(device)
        self._probe_y       = probe_y.to(device)
        self._device        = device
        self._param         = dict(model.named_parameters())[f'{layer_name}.weight']
        self._refresh_every = refresh_every
        self._direction     = None
        self._n_updates     = 0
        self._criterion     = nn.CrossEntropyLoss()
        self._refresh()

    def _refresh(self):
        self._model.eval()
        self._model.zero_grad()
        out  = self._model(self._probe_x)
        loss = self._criterion(out, self._probe_y)
        loss.backward()
        g = self._param.grad
        if g is not None:
            self._direction = g.detach().clone().flatten()
        self._model.zero_grad()
        self._model.train()

    def update(self, gi=None):
        # called on every accepted sample — refresh reference periodically
        self._n_updates += 1
        if self._n_updates % self._refresh_every == 0:
            self._refresh()

    @property
    def direction(self):
        return self._direction

    @property
    def ready(self):
        return self._direction is not None
