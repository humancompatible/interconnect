"""The state of a loop, the one cut per pass, and runs from a chosen state.

Test loop (small enough to check by hand):   r -> A1 -> P -> Z -> A1

    A1  e      = r - s                          (aggregator)
    P   y      = g * e                          (one agent, one mode: no randomness)
    Z   s_new  = alpha * y + (1 - alpha) * s    (ESDelayLogic, the toolkit's delay)

One full pass maps the delay's value s to  alpha * g * (r - s) + (1 - alpha) * s,  whose slope is
(1 - alpha) - alpha * g. get_factor_from_list's A1 -> Z measurement sees only alpha * g.
"""
import pytest
import torch

from humancompatible.interconnect.simulators.nodes.aggregator import Aggregator
from humancompatible.interconnect.simulators.nodes.delay import Delay
from humancompatible.interconnect.simulators.nodes.population import Population
from humancompatible.interconnect.simulators.nodes.reference import ReferenceSignal
from humancompatible.interconnect.simulators.simulation import Simulation
from humancompatible.interconnect.simulators.logic.delays.exponentialSmoothingDelay import ESDelayLogic
from humancompatible.interconnect.simulators.logic.controllers.pi_controller import PiControllerLogic
from humancompatible.interconnect.guarantees.contraction import get_jacobian_norm, pass_jacobian

ALPHA, R = 0.3, 1.0
GAINS = (3.0, 5.0, -2.0, 6.0)


class ErrorLogic:
    """e = r - s, without cutting anything."""

    def __init__(self):
        self.tensors = []

    def forward(self, tensors):
        if len(tensors) == 1:  # start-up segment: the delay has no output yet
            return tensors[0].reshape(1)
        return (tensors[0] - tensors[1]).reshape(1)


class ReRootingErrorLogic(ErrorLogic):
    """The same, but re-rooting its inputs: a cut inside the pass."""

    def forward(self, tensors):
        return super().forward([t.detach().clone().requires_grad_() for t in tensors])


class GainAgentLogic:
    def __init__(self, g):
        self.g = g
        self.tensors = {"e": torch.tensor([0.0])}
        self.variables = ["e"]

    def forward(self, values, number_of_agents):
        return self.g * values["e"]


class TinyLoop(Simulation):
    def __init__(self, g, checkpoint="A1", error_logic=ErrorLogic, alpha=ALPHA):
        super().__init__()
        r = ReferenceSignal(name="r")
        r.set_reference_signal(torch.tensor(R))
        a1 = Aggregator(name="A1", logic=error_logic())
        p = Population(name="P", logic=GainAgentLogic(g), number_of_agents=1)
        z = Delay(name="Z", logic=ESDelayLogic(alpha=alpha))
        self.system.add_nodes([r, a1, p, z])
        for u, v in [(r, a1), (a1, p), (p, z), (z, a1)]:  # r first: A1 receives [r, s]
            self.system.connect_nodes(u, v)
        self.system.set_start_node(r)
        self.system.set_checkpoint_node(self.system.get_node(checkpoint))


def true_slope(g, alpha=ALPHA):
    return (1 - alpha) - alpha * g


def one_pass_formula(s, g, alpha=ALPHA):
    return alpha * g * (R - s) + (1 - alpha) * s


# -- reset ---------------------------------------------------------------------

def test_two_runs_on_one_system_start_the_same():
    sim = TinyLoop(g=3.0)
    sim.system.run(20, disable_tqdm=True)
    first = [float(v) for v in sim.system.get_node("Z").history]
    sim.system.run(20, disable_tqdm=True)
    second = [float(v) for v in sim.system.get_node("Z").history]
    assert first == second


def test_pi_controller_memory_interface():
    pi = PiControllerLogic(kappa=0.5, alpha=0.2)
    pi.forward({"e": torch.tensor([1.0])})
    assert float(pi.get_state()["pi_prev"]) == pytest.approx(0.5)
    pi.set_state({"e_prev": torch.tensor([2.0]), "pi_prev": torch.tensor([3.0])})
    assert float(pi.forward({"e": torch.tensor([1.0])})) == pytest.approx(3.0 + 0.5 * (1.0 - 0.2 * 2.0))
    pi.reset()
    assert float(pi.get_state()["e_prev"]) == 0.0 and float(pi.get_state()["pi_prev"]) == 0.0


# -- what the state is ---------------------------------------------------------

def test_state_depends_on_where_the_loop_is_cut():
    assert TinyLoop(g=3.0, checkpoint="A1").system.state_components() == ["A1", "Z.s"]
    # the delay's output is its memory s, so cutting at Z leaves a single component
    assert TinyLoop(g=3.0, checkpoint="Z").system.state_components() == ["Z.s"]


# -- runs from a chosen state --------------------------------------------------

@pytest.mark.parametrize("s0", [-2.0, 0.0, 0.4, 5.0])
def test_one_pass_from_a_set_state_matches_the_hand_computation(s0):
    sim = TinyLoop(g=3.0, checkpoint="Z")
    sim.system.run(1, disable_tqdm=True, initial_state={"Z.s": torch.tensor([s0])})
    assert float(sim.system.state_trace[0]["end"]["Z.s"]) == pytest.approx(one_pass_formula(s0, 3.0), rel=1e-5)


def test_run_from_a_state_makes_exactly_the_requested_passes():
    sim = TinyLoop(g=3.0, checkpoint="Z")
    sim.system.run(5, disable_tqdm=True, initial_state={"Z.s": torch.tensor([0.4])})
    assert len(sim.system.state_trace) == 5
    assert all(len(sim.system.get_node(n).history) == 5 for n in ("A1", "P", "Z"))
    s = 0.4
    for entry in sim.system.state_trace:
        s = one_pass_formula(s, 3.0)
        assert float(entry["end"]["Z.s"]) == pytest.approx(s, rel=1e-5)


def test_initial_state_must_name_every_component():
    sim = TinyLoop(g=3.0, checkpoint="A1")
    with pytest.raises(ValueError, match="state components"):
        sim.system.run(1, disable_tqdm=True, initial_state={"Z.s": torch.tensor([0.0])})


# -- the one cut per pass: Jacobian of a full pass -----------------------------

@pytest.mark.parametrize("g", GAINS)
def test_pass_jacobian_is_the_true_slope(g):
    sim = TinyLoop(g=g, checkpoint="Z")
    sim.system.run(1, disable_tqdm=True, initial_state={"Z.s": torch.tensor([0.4])})
    J, names = pass_jacobian(sim.system, 0)
    assert names == ["Z.s"]
    assert float(J[0, 0]) == pytest.approx(true_slope(g), rel=1e-5)


@pytest.mark.parametrize("g", GAINS)
def test_true_slope_agrees_with_two_runs(g):
    """Independent of autograd: two runs from nearby states, distance ratio after one pass."""
    ends = []
    for s0 in (0.4, 0.4 + 1e-2):
        sim = TinyLoop(g=g, checkpoint="Z")
        sim.system.run(1, disable_tqdm=True, initial_state={"Z.s": torch.tensor([s0], dtype=torch.float64)})
        ends.append(float(sim.system.state_trace[0]["end"]["Z.s"]))
    assert (ends[1] - ends[0]) / 1e-2 == pytest.approx(true_slope(g), rel=1e-5)


@pytest.mark.parametrize("g", GAINS)
def test_jacobian_with_the_cut_at_A1_has_both_components(g):
    sim = TinyLoop(g=g, checkpoint="A1")
    sim.system.run(1, disable_tqdm=True, initial_state={"A1": torch.tensor([0.6]), "Z.s": torch.tensor([0.4])})
    J, names = pass_jacobian(sim.system, 0)
    assert names == ["A1", "Z.s"]
    expected = torch.tensor([[-ALPHA * g, -(1 - ALPHA)],
                             [ALPHA * g, 1 - ALPHA]])
    assert torch.allclose(J, expected, atol=1e-6)


def test_every_pass_of_a_long_run_has_its_own_jacobian():
    sim = TinyLoop(g=5.0, checkpoint="Z")
    sim.system.run(10, disable_tqdm=True)
    assert sim.system.state_trace[0]["start"] is None  # start-up segment
    for k in range(1, 11):
        J, _ = pass_jacobian(sim.system, k)
        assert float(J[0, 0]) == pytest.approx(true_slope(5.0), rel=1e-5)


def test_autograd_reaches_the_callers_tensor():
    x = torch.tensor([0.4], requires_grad=True)
    sim = TinyLoop(g=-2.0, checkpoint="Z")
    sim.system.run(1, disable_tqdm=True, initial_state={"Z.s": x})
    end = sim.system.state_trace[0]["end"]["Z.s"]
    assert float(get_jacobian_norm(x, end)) == pytest.approx(abs(true_slope(-2.0)), rel=1e-5)


def test_cheap_check_catches_a_cut_inside_the_pass():
    sim = TinyLoop(g=3.0, checkpoint="A1", error_logic=ReRootingErrorLogic)
    sim.system.run(1, disable_tqdm=True, initial_state={"A1": torch.tensor([0.6]), "Z.s": torch.tensor([0.4])})
    with pytest.raises(ValueError, match="no autograd path"):
        pass_jacobian(sim.system, 0)


# -- get_factor_from_list's per-pass quantity is unchanged by the cut ----------

@pytest.mark.parametrize("g", GAINS)
def test_A1_to_Z_measurement_is_unchanged(g):
    """get_factor_from_list averages this per-pass quantity: alpha * |g|."""
    sim = TinyLoop(g=g, checkpoint="A1", error_logic=ReRootingErrorLogic)
    sim.system.run(5, disable_tqdm=True)
    a1, z = sim.system.get_node("A1").history, sim.system.get_node("Z").history
    for j in range(5):
        assert float(get_jacobian_norm(a1[j], z[j])) == pytest.approx(ALPHA * abs(g), rel=1e-5)
