import torch


class ESDelayLogic:
    """Exponential smoothing delay: ``s_new = alpha * x + (1 - alpha) * s_old``; the output is ``s_new``.

    Memory: ``s``, the smoothed value carried from one pass of the loop to the next. It is exposed
    through ``get_state`` / ``set_state`` / ``reset``, so ``ControlSystem.run()`` can reset it, start
    a run from a chosen value of it, and cut the autograd graph at the end of every pass.
    The output of this logic is its memory ``s`` itself (``output_state = "s"``): if the loop is cut
    at this node, ``s`` is one state component, not two.

    :param alpha: weight of the new input, in (0, 1].
    :param initial_s: value of ``s`` before the first pass (after every ``reset``).
    """

    output_state = "s"

    def __init__(self, alpha=0.3, initial_s=0.0):
        self.tensors = {"x": torch.tensor([0.0], requires_grad=True)}
        self.variables = ["x"]
        self.alpha = alpha
        self.initial_s = initial_s
        self.reset()

    def get_state(self):
        return {"s": self.tensors["s"]}

    def set_state(self, state):
        self.tensors["s"] = state["s"]

    def reset(self):
        self.tensors["s"] = torch.tensor([float(self.initial_s)], requires_grad=True)

    def forward(self, values):
        self.tensors["x"] = values["x"]
        self.tensors["s"] = self.tensors["x"] * self.alpha + self.tensors["s"] * (1.0 - self.alpha)
        result = self.tensors["s"]
        return result
