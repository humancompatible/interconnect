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
        Remove a node from the control system.

        :param node: The node to remove from the control system.
        :type node: Node object (e.g. Controller, Filter, Population), required

        :raises ValueError: If the node is not in the list of nodes.

        :return: None
        """
        #if the node is not in the list of nodes, raise an error
        if node not in self.nodes:
            raise ValueError("Node is not in the list of nodes.")
        self.nodes.remove(node)

    def remove_nodes(self, nodes):
        """
        Remove multiple nodes from the control system.

        :param nodes: A list of nodes to remove from the control system.
        :type nodes: List of Node objects (e.g. Controller, Filter, Population), required

        :raises ValueError: If a node is not in the list of nodes.

        :return: None
        """
        for node in nodes:
            if node not in self.nodes:
                raise ValueError(f"Node {node.name} is not in the list of nodes.")
            self.nodes.remove(node)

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

        state_locations = self._state_locations()
        for _ in range(reruns):
            # print("Rerun...")
            self._resetNodes()
            for node in self.nodes:
                self.run_times[node.name] = []

            self.iteration_count = 0  # Reset the iteration count before starting

            queue = deque([self.startNode])
            visited = set()

            with tqdm(total=20, desc="Training Control System", disable=True) as pbar:
                while self.iteration_count < iterations:
                    node = queue.popleft()
                    if node in visited:
                        continue
                    visited.add(node)

                    if show_trace:
                        print(f"NODE: {node.name}\n   INPUT: {[input_node.outputValue for input_node in node.inputs]}")

                    input_signals = [input_node.outputValue for input_node in node.inputs]
                    # Flatten the list of lists
                    input_signals = [signal for signal in input_signals if type(signal) is torch.Tensor]

                    start_time = time.time()
                    response = node._step(input_signals)
                    end_time = time.time()
                    self.run_times[node.name].append(end_time - start_time)

                    if show_trace:
                        print(f"   OUTPUT: {response}")

                    if node == self.checkpointNode:
                        if (self.iteration_count != 0) and (self.iteration_count != iterations - 1):
                            cur_loss = self.loss_function(-input_signals[1], input_signals[0].unsqueeze(0))
                            self.optimizer.zero_grad()
                            cur_loss.backward(retain_graph=False)
                            torch.nn.utils.clip_grad_norm_(self.learning_model.parameters(), 1.0)
                            self.optimizer.step()
                        self._cut_state(state_locations)  # the one cut per pass, as in run()

                        self.iteration_count += 1

                        if show_loss and (self.iteration_count != 1):
                            print(f"Loss: {cur_loss}")

                        if show_trace:
                            print(f"Checkpoint: Iteration {self.iteration_count - 1}")
                        visited.clear()  # Clear the visited set for the next iteration
                        pbar.update(1)  # Update the progress bar

                    for output_node in node.outputs:
                        if output_node not in visited:
                            queue.append(output_node)

        self.learning_model.eval()
        torch.save(self.learning_model.state_dict(), destination_file)


    def run(self, iterations, show_trace=False, show_loss=False, disable_tqdm=False, initial_outputs=None,
            initial_state=None):
        """
        Run the control system for a specified number of iterations.

        One iteration (one *pass*) ends every time the checkpoint node fires. At that moment the
        toolkit cuts the autograd graph once: every value that the next pass needs from this one
        (the *state*, see :meth:`state_components`) is replaced by a fresh autograd leaf with the
        same value. A gradient therefore never reaches back further than one pass, and logics do not
        need ``.detach()`` for that. The state before and after every pass is recorded in
        :attr:`state_trace`, so the Jacobian of one full pass can be taken afterwards.

        Without ``initial_state`` the run starts from the start node with every node empty, and the
        first segment (start node up to the first time the checkpoint fires) is a start-up segment,
        not a full pass; ``iterations`` full passes follow it. With ``initial_state`` the run
        starts at the checkpoint with the given state and makes exactly ``iterations`` full passes.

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
            nodes' history. Autograd connections are kept, so the outputs of the run can be
            differentiated with respect to them.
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
        structure = self._pass_structure()
        state_locations = self._state_locations(structure)

        if initial_state is None:
            queue = deque([self.startNode])
            passes_to_run = iterations + 1  # the start-up segment counts as the first one
            self.state_trace = [{"start": None, "end": None}]
        else:
            # Nodes outside the loop (e.g. reference signals) are evaluated once, then the
            # state is set and the traversal continues exactly as after a checkpoint.
            for node in structure["constants"]:
                self._step_node(node, show_trace)
            start = self._initial_state_values(initial_state, state_locations)
            self._write_state(start, state_locations)
            queue = deque(structure["queue_after_checkpoint"])
            passes_to_run = iterations
            self.state_trace = [{"start": start, "end": None}]
        visited = set()

        with tqdm(total=iterations, desc="Running Control System", disable=disable_tqdm) as pbar:
            while self.iteration_count < passes_to_run:
                node = queue.popleft()
                if node in visited:
                    continue
                visited.add(node)

                self._step_node(node, show_trace)

                if node == self.checkpointNode:
                    self.iteration_count += 1
                    end, start = self._cut_state(state_locations)
                    self.state_trace[-1]["end"] = end
                    if self.iteration_count < passes_to_run:
                        self.state_trace.append({"start": start, "end": None})

                    if show_trace:
                        print(f"Checkpoint: Iteration {self.iteration_count - 1}")
                    visited.clear()  # Clear the visited set for the next iteration
                    pbar.update(1)  # Update the progress bar

                for output_node in node.outputs:
                    if output_node not in visited:
                        queue.append(output_node)

    def _step_node(self, node, show_trace=False):
        """Evaluate one node on its inputs' current outputs and record its run time."""
        if show_trace:
            print(f"NODE: {node.name}\n   INPUT: {[input_node.outputValue for input_node in node.inputs]}")

        input_signals = [input_node.outputValue for input_node in node.inputs]
        # Flatten the list of lists
        input_signals = [signal for signal in input_signals if type(signal) is torch.Tensor]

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

    def _pass_structure(self, passes=3):
        """Order in which run() evaluates the nodes, found by replaying its traversal without
        evaluating anything (the order depends only on the graph, the start and the checkpoint).

        Returns a dict with
            ``startup``                 nodes of the start-up segment (start node up to the first checkpoint),
            ``order``                   nodes of one full pass, in evaluation order,
            ``constants``               start-up nodes that are not part of a pass (evaluated once, e.g. r),
            ``outputs_read``            nodes whose output a pass reads before computing it again, i.e.
                                        the outputs that cross the checkpoint,
            ``queue_after_checkpoint``  run()'s to-do list of nodes right after the checkpoint fires.
        """
        queue, visited = deque([self.startNode]), set()
        segments, queues_after_checkpoint = [[]], []
        steps, limit = 0, (passes + 2) * (len(self.nodes) + 1) ** 2
        while len(segments) <= passes:
            if not queue or steps > limit:
                raise ValueError("The traversal does not reach the checkpoint node repeatedly.")
            steps += 1
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            segments[-1].append(node)
            if node == self.checkpointNode:
                visited.clear()
                segments.append([])
            for output_node in node.outputs:
                if output_node not in visited:
                    queue.append(output_node)
            if node == self.checkpointNode:
                queues_after_checkpoint.append(list(queue))
        order = segments[1]
        if any(segment != order for segment in segments[2:passes]):
            raise ValueError("The order of nodes differs between passes; the state of the loop is not defined.")
        in_pass = set(order)
        outputs_read, evaluated = [], set()
        for node in order:
            for input_node in node.inputs:
                if input_node in in_pass and input_node not in evaluated and input_node not in outputs_read:
                    outputs_read.append(input_node)
            evaluated.add(node)
        return {"startup": segments[0], "order": order,
                "constants": [n for n in segments[0] if n not in in_pass],
                "outputs_read": outputs_read, "queue_after_checkpoint": queues_after_checkpoint[1]}

    def _state_locations(self, structure=None):
        """Where the value of every state component lives: a list of (name, node, key, output_is_read).

        ``key`` is None if the value is the node's output, or the name of a memory entry of the node's
        logic. ``output_is_read`` is True if the next pass reads the node's output, so writing the
        state must also set it. An output that is its logic's own memory (``logic.output_state``) is
        one component.
        """
        structure = self._pass_structure() if structure is None else structure
        state_locations, names = [], set()
        for node in structure["outputs_read"]:
            key = getattr(node.logic, "output_state", None) if self._has_memory(node.logic) else None
            name = node.name if key is None else f"{node.name}.{key}"
            state_locations.append((name, node, key, True))
            names.add(name)
        for node in self.nodes:
            if self._has_memory(node.logic):
                for key in node.logic.get_state():
                    name = f"{node.name}.{key}"
                    if name not in names:
                        state_locations.append((name, node, key, False))
                        names.add(name)
        return state_locations

    def state_components(self):
        """Names of the components of the loop's state at the checkpoint.

        The state is everything one pass needs from the previous one: the output of every node that
        a pass reads before computing it again (written as the node's name), and the memory of every
        logic that implements ``get_state`` / ``set_state`` / ``reset`` (written ``node.key``, e.g.
        ``Z.s`` for an exponential-smoothing delay named Z). Which values these are depends on where
        the checkpoint is: the checkpoint is where the loop is cut.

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
