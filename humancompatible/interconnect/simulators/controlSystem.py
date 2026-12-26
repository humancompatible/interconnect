import time
from collections import deque

import numpy as np
import torch
from tqdm import tqdm


class ControlSystem:
    def __init__(self):
        """
        Initialize the control system.
        """
        self.nodes = []
        self.startNode = None
        self.checkpointNode = None
        self.iteration_count = 0
        self.run_times = {}
        self.learning_model = None
        self.loss_function = None
        self.optimizer = None
        # One entry per segment of the last run(): {"start": state at its start, "end": state at its end}.
        self.state_trace = []

    def add_node(self, node):
        """
        Add a node to the control system.

        :param node: The node to add to the control system.
        :type node: Node object (e.g. Controller, Filter, Population), required

        :return: None
        """
        self.nodes.append(node)

    def add_nodes(self, nodes):
        """
        Add multiple nodes to the control system.

        :param nodes: A list of nodes to add to the control system.
        :type nodes: List of Node objects (e.g. Controller, Filter, Population), required

        :return: None
        """
        self.nodes.extend(nodes)

    def remove_node(self, node):
        """
        Remove a node from the control system, together with its connections to other nodes.

        :param node: The node to remove from the control system.
        :type node: Node object (e.g. Controller, Filter, Population), required

        :raises ValueError: If the node is not in the list of nodes.

        :return: None
        """
        #if the node is not in the list of nodes, raise an error
        if node not in self.nodes:
            raise ValueError("Node is not in the list of nodes.")
        for other in self.nodes:
            other.inputs = [n for n in other.inputs if n is not node]
            other.outputs = [n for n in other.outputs if n is not node]
        node.inputs, node.outputs = [], []
        self.nodes.remove(node)

    def remove_nodes(self, nodes):
        """
        Remove multiple nodes from the control system, together with their connections to other nodes.

        :param nodes: A list of nodes to remove from the control system.
        :type nodes: List of Node objects (e.g. Controller, Filter, Population), required

        :raises ValueError: If a node is not in the list of nodes.

        :return: None
        """
        for node in nodes:
            if node not in self.nodes:
                raise ValueError(f"Node {node.name} is not in the list of nodes.")
            self.remove_node(node)

    def connect_nodes(self, node1, node2):
        """
        Connect two nodes in the control system.

        :param node1: The first node, that will send signals to the second node.
        :type node1: Node object (e.g. Controller, Filter, Population), required

        :param node2: The second node, that will receive signals from the first node.
        :type node2: Node object (e.g. Controller, Filter, Population), required

        :raises ValueError: If either node is not in the list of nodes.

        :return: None
        """
        #if either node is not in the list of nodes, raise an error
        if node1 not in self.nodes or node2 not in self.nodes:
            raise ValueError("Node is not in the list of nodes.")

        node1._add_output(node2)
        node2._add_input(node1)

    def get_node(self, name):
        """
        Get a node from the node list by its name.

        :param name: The name of the node.
        :type name: str

        :return: The node with the given name.
        :rtype: Node

        :raises ValueError: If the node is not in the list of nodes.
        """
        for node in self.nodes:
            if node.name == name:
                return node
        raise ValueError(f"Node with name {name} does not exist.")

    def check_system(self):
        """
        Check the control system for errors.

        :return: True if the system passes every check.
        :raises ValueError: If any check fails; the message lists every problem found.
        """
        errors = []

        # Check that there is a start node
        if self.startNode is None:
            errors.append("No start node has been set.")

        # Check there is a checkpoint node
        if self.checkpointNode is None:
            errors.append("No checkpoint node has been set.")

        if len(errors) == 0:

            node_names = []
            for node in self.nodes:
                # Check for duplicate node names
                if node.name in node_names:
                    errors.append(f"Duplicate node name: {node.name}")
                node_names.append(node.name)

                # Check for valid node types
                if node.type not in ["Controller", "Filter", "Population", "Aggregator", "ReferenceSignal", "Delay"]:
                    errors.append(f"Invalid node type for node {node.name}: {node.type}")

                # Check for many-to-one connections for non-Aggregator nodes
                if len(node.inputs) > 1 and node.type != "Aggregator":
                    errors.append(f"Node {node.name} has multiple input connections but is not an Aggregator.")

                # Check for nodes with no connections
                if len(node.inputs) == 0 and len(node.outputs) == 0:
                    errors.append(f"Node {node.name} is not connected to any other node.")

            # Check that the checkpoint node is part of a loop
            visited = set()
            queue = deque([self.checkpointNode])
            checkpoint_in_loop = False

            while queue:
                node = queue.popleft()
                visited.add(node)
                for output_node in node.outputs:
                    if output_node == self.checkpointNode:
                        checkpoint_in_loop = True
                        break
                    if output_node not in visited:
                        queue.append(output_node)
                if checkpoint_in_loop:
                    break

            if not checkpoint_in_loop:
                errors.append("The checkpoint node is not part of a loop.")

            # Check for unreachable nodes
            visited = set()
            queue = deque([self.startNode])
            while queue:
                node = queue.popleft()
                visited.add(node)
                for output_node in node.outputs:
                    if output_node not in visited:
                        queue.append(output_node)

            unreachable_nodes = set(self.nodes) - visited
            if unreachable_nodes:
                errors.append(f"Unreachable nodes detected: {', '.join([node.name for node in unreachable_nodes])}")

            # Check that the checkpoint cuts every cycle, so that one pass has a well-defined order
            if checkpoint_in_loop:
                try:
                    self._schedule()
                except ValueError as e:
                    errors.append(str(e))

        # check there is at least one population node
        population_nodes = [node for node in self.nodes if node.type == "Population"]
        if len(population_nodes) == 0:
            errors.append("No Population nodes have been added to the control system.")

        if len(errors) > 0:
            raise ValueError("Invalid Control System Configuration:\n" + "\n".join(errors))
        else:
            return True

    def set_start_node(self, node):
        """
        Set the start node for the control system.

        :param node: The node to set as the start node.
        :type node: Node object (e.g. Controller, Filter, Population), required

        :raises ValueError: If the node is not in the list of nodes.

        :return: None
        """
        #if the node is not in the list of nodes, raise an error
        if node not in self.nodes:
            raise ValueError("Node is not in the list of nodes.")

        self.startNode = node

    def set_checkpoint_node(self, node):
        """
        Set the checkpoint node for the control system.

        :param node: The node to set as the checkpoint node.
        :type node: Node object (e.g. Controller, Filter, Population), required

        :raises ValueError: If the node is not in the list of nodes.

        :return: None
        """
        #if the node is not in the list of nodes, raise an error
        if node not in self.nodes:
            raise ValueError("Node is not in the list of nodes.")
        self.checkpointNode = node

    def set_learning_model(self, learning_model):
        """
        Set the learning model for the control system.

        :param learning_model: The learning model to set.

        :return: None

        """
        self.learning_model = learning_model

    def set_loss_function(self, loss_function):
        """
        Set the loss function for the control system.

        :param loss_function: The loss function to set.
        :type loss_function: torch.nn.modules.loss

        :return: None
        """
        self.loss_function = loss_function

    def set_optimizer(self, optimizer):
        """
        Set the optimizer for the control system.
        :param optimizer: The optimizer that will be used for training.
        :type optimizer: torch.optim.Optimizer

        :return: None
        """
        self.optimizer = optimizer

    def estimate_probabilities(self, p_num):
        estimated_probs = [[] for _ in range(p_num)]
        for j in range(p_num):
            p_name = "P" + str(j + 1)
            estimated_probs[j] = self.get_node(p_name).logic.n / np.sum(self.get_node(p_name).logic.n)
        return estimated_probs

    def train(self, destination_file, iterations=10, reruns=5, show_trace=False, show_loss=False):
        if self.learning_model is None:
            print("learning model is not set")
            return
        self.learning_model.train()
        torch.autograd.set_detect_anomaly(True)

        self.check_system()

        schedule = self._schedule()
        state_locations = self._state_locations(schedule)
        # The start-up segment and iterations - 1 full passes: the checkpoint is evaluated `iterations` times.
        segments = [schedule["startup"]] + [schedule["order"]] * (iterations - 1) if iterations > 0 else []
        for _ in range(reruns):
            self._resetNodes()
            for node in self.nodes:
                self.run_times[node.name] = []
            self.iteration_count = 0

            for node in schedule["before"]:
                self._step_node(node, show_trace)
            for segment in segments:
                cur_loss = None
                for node in segment:
                    self._step_node(node, show_trace)
                    if node == self.checkpointNode and self.iteration_count not in (0, iterations - 1):
                        input_signals = self._input_signals(node)
                        cur_loss = self.loss_function(-input_signals[1], input_signals[0].unsqueeze(0))
                        self.optimizer.zero_grad()
                        cur_loss.backward(retain_graph=False)
                        torch.nn.utils.clip_grad_norm_(self.learning_model.parameters(), 1.0)
                        self.optimizer.step()
                self._cut_state(state_locations)
                self.iteration_count += 1

                if show_loss and cur_loss is not None:
                    print(f"Loss: {cur_loss}")
                if show_trace:
                    print(f"Checkpoint: Iteration {self.iteration_count - 1}")

        self.learning_model.eval()
        torch.save(self.learning_model.state_dict(), destination_file)


    def run(self, iterations, show_trace=False, show_loss=False, disable_tqdm=False, initial_outputs=None,
            initial_state=None):
        """
        Run the control system for a specified number of iterations.

        The loop is cut at the checkpoint: the checkpoint's output is the value the next pass starts
        from. One iteration (one *pass*) evaluates every node the loop feeds exactly once, each after
        all the nodes it reads from, so the checkpoint is the last node of its loop (see
        :meth:`_schedule`). Nodes the loop does not feed, such as reference signals, are evaluated
        once at the start of the run.

        After every pass the toolkit cuts the autograd graph once: every value that the next pass
        needs from this one (the *state*, see :meth:`state_components`) is replaced by a fresh
        autograd leaf with the same value. A gradient therefore never reaches back further than one
        pass, and logics do not need ``.detach()`` for that. The state before and after every pass
        is recorded in :attr:`state_trace`, so the Jacobian of one full pass can be taken afterwards.

        Without ``initial_state`` the checkpoint has no output yet, so a start-up segment comes
        first: the nodes that can be reached from the start node without passing through the
        checkpoint are evaluated once, with the feedback from the loop still missing. ``iterations``
        full passes follow it. With ``initial_state`` the run starts from the given state and makes
        exactly ``iterations`` full passes.

        :param iterations: The number of iterations to run the control system for.
        :type iterations: Integer, required

        :param show_trace: Whether to display the trace of the control system during execution.
        :type show_trace: Boolean, optional, default=False

        :param show_loss: Whether to display the loss during execution.
        :type show_loss: Boolean, optional, default=False

        :param disable_tqdm: Whether to disable the tqdm progress bar during execution.
        :type disable_tqdm: Boolean, optional, default=False

        :param initial_outputs: Output values that nodes hold before the first iteration, keyed by node
            or node name. Nodes that read a loop's feedback in the first iteration see these values
            instead of nothing, so a run can start from a chosen state. They are not added to the
            nodes' history. Autograd connections to them reach only to the end of the start-up
            segment, where the graph is cut; to differentiate a pass with respect to its starting
            values, use ``initial_state``.
        :type initial_outputs: dict, optional, default=None

        :param initial_state: Value of every state component (names from :meth:`state_components`)
            at the start of the run. The run then begins right after the checkpoint and the first
            pass is a full pass from this state. A floating-point value that does not require
            gradients is turned into an autograd leaf; a value that already requires gradients is
            used as given, so results can be differentiated with respect to the caller's tensor.
            Cannot be combined with ``initial_outputs``.
        :type initial_state: dict, optional, default=None

        :return: None
        """
        if self.learning_model is not None:
            self.learning_model.eval()
        if initial_state is not None and initial_outputs:
            raise ValueError("Give either initial_state or initial_outputs, not both.")

        self.check_system()
        self._resetNodes()
        for node, value in (initial_outputs or {}).items():
            node = self.get_node(node) if isinstance(node, str) else node
            if node not in self.nodes:
                raise ValueError(f"initial_outputs: node {node.name} is not part of this control system.")
            node.outputValue = value
        for node in self.nodes:
            self.run_times[node.name] = []
        self.iteration_count = 0  # Reset the iteration count before starting
        schedule = self._schedule()
        state_locations = self._state_locations(schedule)

        for node in schedule["before"]:
            self._step_node(node, show_trace)
        if initial_state is None:
            segments = [schedule["startup"]] + [schedule["order"]] * iterations
            self.state_trace = [{"start": None, "end": None}]
        else:
            start = self._initial_state_values(initial_state, state_locations)
            self._write_state(start, state_locations)
            segments = [schedule["order"]] * iterations
            self.state_trace = [{"start": start, "end": None}]
        startup_segments = len(segments) - iterations

        with tqdm(total=iterations, desc="Running Control System", disable=disable_tqdm) as pbar:
            for i, segment in enumerate(segments):
                for node in segment:
                    self._step_node(node, show_trace)
                self.iteration_count += 1
                end, start = self._cut_state(state_locations)
                self.state_trace[-1]["end"] = end
                if i < len(segments) - 1:
                    self.state_trace.append({"start": start, "end": None})

                if show_trace:
                    print(f"Checkpoint: Iteration {self.iteration_count - 1}")
                if i >= startup_segments:
                    pbar.update(1)

    @staticmethod
    def _input_signals(node):
        """The current outputs of the node's inputs. Inputs that have not produced a tensor yet (in
        the start-up segment, the feedback from the loop) are left out."""
        return [input_node.outputValue for input_node in node.inputs if type(input_node.outputValue) is torch.Tensor]

    def _step_node(self, node, show_trace=False):
        """Evaluate one node on its inputs' current outputs and record its run time."""
        if show_trace:
            print(f"NODE: {node.name}\n   INPUT: {[input_node.outputValue for input_node in node.inputs]}")

        input_signals = self._input_signals(node)
        start_time = time.time()
        response = node._step(input_signals)
        end_time = time.time()
        self.run_times[node.name].append(end_time - start_time)

        if show_trace:
            print(f"   OUTPUT: {response}")
        return response

    # ------------------------------------------------------------------ state of the loop

    @staticmethod
    def _has_memory(logic):
        """A logic keeps memory between passes if it implements get_state, set_state and reset."""
        return all(callable(getattr(logic, name, None)) for name in ("get_state", "set_state", "reset"))

    @staticmethod
    def _reachable(nodes, neighbours):
        """The given nodes and every node reachable from them through ``neighbours(node)``."""
        seen, stack = set(), list(nodes)
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(neighbours(node))
        return seen

    def _schedule(self):
        """The order in which run() evaluates the nodes, computed once from the connections.

        The loop is cut at the checkpoint: the connections from the checkpoint to the other nodes of
        its loop carry the value of the previous pass. Without them the graph has no cycle, so every
        node can be evaluated after all the nodes it reads from ("dependencies first"). Nodes that do
        not depend on each other keep the order in which they were added to the system.

        Returns a dict with
            ``before``   nodes the loop does not feed (e.g. reference signals), evaluated once, first,
            ``startup``  the start-up segment of a run without ``initial_state``: the nodes of a pass
                         reachable from the start node without passing through the checkpoint, in
                         pass order,
            ``order``    one full pass: every node the loop feeds, i.e. the loop itself (the
                         checkpoint last) and nodes that only read from it, each once,
            ``loop``     the nodes of the checkpoint's loop.

        :raises ValueError: if a cycle does not go through the checkpoint.
        """
        checkpoint = self.checkpointNode
        fed = self._reachable(checkpoint.outputs, lambda n: n.outputs)
        feeding = self._reachable(checkpoint.inputs, lambda n: n.inputs)
        loop = (fed & feeding) | {checkpoint}

        def kept(u, v):
            return not (u is checkpoint and v in loop)

        index = {node: i for i, node in enumerate(self.nodes)}
        pending = {node: sum(1 for u in node.inputs if kept(u, node)) for node in self.nodes}
        ready = sorted((node for node in self.nodes if pending[node] == 0), key=index.get)
        order = []
        while ready:
            node = ready.pop(0)
            order.append(node)
            for v in node.outputs:
                if kept(node, v):
                    pending[v] -= 1
                    if pending[v] == 0:
                        ready.append(v)
            ready.sort(key=index.get)
        if len(order) < len(self.nodes):
            left = ", ".join(node.name for node in self.nodes if node not in order)
            raise ValueError(f"The checkpoint {checkpoint.name} does not cut every cycle: there is a cycle "
                             f"that does not go through it (among the nodes {left}). The checkpoint must lie "
                             f"on every cycle, e.g. on the path all parallel branches of the loop share.")

        before = [node for node in order if node not in fed]
        in_pass = [node for node in order if node in fed]
        started = self._reachable([self.startNode],
                                  lambda n: [v for v in n.outputs if kept(n, v)])
        return {"before": before, "startup": [node for node in in_pass if node in started],
                "order": in_pass, "loop": loop}

    def _state_locations(self, schedule=None):
        """Where the value of every state component lives: a list of (name, node, key, output_is_read).

        ``key`` is None if the value is the node's output, or the name of a memory entry of the node's
        logic. ``output_is_read`` is True if the next pass reads the node's output, so writing the
        state must also set it; with the loop cut at the checkpoint, that is the checkpoint's output
        only. An output that is its logic's own memory (``logic.output_state``) is one component.
        """
        schedule = self._schedule() if schedule is None else schedule
        checkpoint = self.checkpointNode
        key = getattr(checkpoint.logic, "output_state", None) if self._has_memory(checkpoint.logic) else None
        name = checkpoint.name if key is None else f"{checkpoint.name}.{key}"
        state_locations, names = [(name, checkpoint, key, True)], {name}
        for node in schedule["order"]:
            if self._has_memory(node.logic):
                for key in node.logic.get_state():
                    name = f"{node.name}.{key}"
                    if name not in names:
                        state_locations.append((name, node, key, False))
                        names.add(name)
        return state_locations

    def state_components(self):
        """Names of the components of the loop's state at the checkpoint.

        The state is everything one pass needs from the previous one: the checkpoint's output (written
        as the node's name; the loop is cut there), and the memory of every logic in the pass that
        implements ``get_state`` / ``set_state`` / ``reset`` (written ``node.key``, e.g. ``Z.s`` for an
        exponential-smoothing delay named Z). Which values these are depends on where the checkpoint is.

        :return: list of str
        """
        return [name for name, _, _, _ in self._state_locations()]

    def get_state(self):
        """Current value of every state component, keyed by :meth:`state_components` names."""
        return self._read_state(self._state_locations())

    @staticmethod
    def _read_state(state_locations):
        state = {}
        for name, node, key, _ in state_locations:
            state[name] = node.outputValue if key is None else node.logic.get_state()[key]
        return state

    @staticmethod
    def _write_state(state, state_locations):
        for name, node, key, output_is_read in state_locations:
            value = state[name]
            if key is not None:
                memory = node.logic.get_state()
                memory[key] = value
                node.logic.set_state(memory)
            if output_is_read:
                node.outputValue = value

    @staticmethod
    def _leaf(value):
        """The same value as a fresh autograd leaf (floating-point tensors only)."""
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            return value.detach().requires_grad_()
        return value

    def _initial_state_values(self, initial_state, state_locations):
        expected = [name for name, _, _, _ in state_locations]
        missing = [name for name in expected if name not in initial_state]
        unknown = [name for name in initial_state if name not in expected]
        if missing or unknown:
            raise ValueError(f"initial_state must give exactly the state components {expected} "
                             f"(missing: {missing}, unknown: {unknown}).")
        start = {}
        for name in expected:
            value = initial_state[name]
            if isinstance(value, torch.Tensor) and value.is_floating_point() and not value.requires_grad:
                value = self._leaf(value)
            start[name] = value
        return start

    def _cut_state(self, state_locations):
        """The one cut per pass: replace every state component by a fresh leaf with the same value.

        Returns (end, start): the state at the end of the pass that just finished (still connected
        to that pass's graph) and the leaves the next pass starts from. If the next pass reads a
        node's output, its last history entry is replaced by the leaf, so history values are the
        values the next pass reads.
        """
        end = self._read_state(state_locations)
        start = {name: self._leaf(value) for name, value in end.items()}
        self._write_state(start, state_locations)
        for name, node, _, output_is_read in state_locations:
            if output_is_read and node.history and node.history[-1] is end[name]:
                node.history[-1] = start[name]
        return end, start

    def _resetNodes(self):
        """
        Reset the output values and history of all nodes in the control system, and the memory of
        every logic that keeps memory between passes (see :meth:`state_components`).

        :return: None
        """
        for node in self.nodes:
            node.outputValue = []
            node.history = []
            if self._has_memory(node.logic):
                node.logic.reset()
        self.state_trace = []
