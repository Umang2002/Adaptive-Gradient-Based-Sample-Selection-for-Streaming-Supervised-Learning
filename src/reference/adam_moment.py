class AdamMomentRef:
    def __init__(self, model, optimizer, layer_name='fc'):
        # reads SGD momentum buffer live — no manual accumulation needed
        self._param = dict(model.named_parameters())[f'{layer_name}.weight']
        self._opt   = optimizer

    def update(self, gi):
        pass   # optimizer.step() already updated momentum buffer

    @property
    def direction(self):
        state = self._opt.state.get(self._param, {})
        buf   = state.get('momentum_buffer', None)
        if buf is None:
            return None
        return buf.detach().clone().flatten()

    @property
    def ready(self):
        state = self._opt.state.get(self._param, {})
        return 'momentum_buffer' in state
