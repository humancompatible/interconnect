import torch


class PiControllerLogic:
    """Incremental PI controller: ``pi = pi_prev + kappa * (e - alpha * e_prev)``.

    Memory: ``e_prev`` (last error) and ``pi_prev`` (last output), carried from one pass of the loop
    to the next and exposed through ``get_state`` / ``set_state`` / ``reset``. The output is
    ``pi_prev`` after the update (``output_state = "pi_prev"``).
    """

    output_state = "pi_prev"

    def __init__(self, kappa=0.000001, alpha=0.000001):
        self.tensors = {"kappa": torch.tensor([kappa], requires_grad=True, dtype=torch.float),
                        "alpha": torch.tensor([alpha], requires_grad=True, dtype=torch.float),
                        "e": torch.tensor([0.0], requires_grad=True),
                        }
        self.variables = ["e"]
        self.reset()

    def get_state(self):
        return {"e_prev": self.tensors["e_prev"], "pi_prev": self.tensors["pi_prev"]}

    def set_state(self, state):
        self.tensors["e_prev"] = state["e_prev"]
        self.tensors["pi_prev"] = state["pi_prev"]

    def reset(self):
        self.tensors["e_prev"] = torch.tensor([0.0], requires_grad=True)
        self.tensors["pi_prev"] = torch.tensor([0.0], requires_grad=True)

    def forward(self, values):
        # controller accepts error (agg1_output = refsig + (-filter))
        self.tensors["e"] = values["e"]
        # Compute the output based on input values
        result = (self.tensors["pi_prev"] + self.tensors["kappa"] * (
                    self.tensors["e"] - self.tensors["alpha"] * self.tensors["e_prev"]))
        # Update internal state
        self.tensors["e_prev"] = self.tensors["e"]
        self.tensors["pi_prev"] = result
        return result
