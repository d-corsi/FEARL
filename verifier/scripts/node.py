from __future__ import annotations

import numpy as np
import torch

np.random.seed(2)


class Node:
    """
    Tree node representing a rectangle in input space.

    Each node stores a bounding box and cached statistics used by the
    splitting heuristics in eProVe.
    """

    def __init__(
        self,
        value,
        network,
        split_node_heu,
        split_pos_heu,
        split_test_heu,
        max_depth: int = 18,
        depth: int = 0,
        parent=None,
    ):
        self.value = np.asarray(value, dtype=np.float32)
        self.parent = parent
        self.network = network
        self.depth = int(depth)
        self.max_depth = int(max_depth)

        self.split_node_heu = split_node_heu
        self.split_pos_heu = split_pos_heu
        self.split_test_heu = split_test_heu

        self._probability = None
        self._children = [None, None]

        # Cached statistics used by distribution-based heuristics.
        self._propagated_median = None
        self._max_pivots = None
        self._min_pivots = None

        # For debugging: index of the dimension chosen for the split.
        self.splitted_on = None

    def get_probability(self, point_cloud: int = 1000) -> float:
        """
        Estimate the safety probability by sampling points in the node.
        """
        if self._probability is not None:
            return self._probability

        samples = np.random.uniform(
            self.value[:, 0],
            self.value[:, 1],
            size=(point_cloud, self.value.shape[0]),
        ).astype(np.float32)
        network_input = torch.from_numpy(samples)

        device = None
        if hasattr(self.network, "parameters"):
            try:
                device = next(self.network.parameters()).device
            except StopIteration:
                device = None
        if device is not None:
            network_input = network_input.to(device)

        network_output = self.network(network_input).detach().cpu().numpy()
        safe_mask = network_output.reshape(-1) > 0
        self._probability = float(safe_mask.mean())

        if self._probability in (0.0, 1.0):
            zeros = np.zeros(self.value.shape[0], dtype=np.float32)
            self._propagated_median = zeros
            self._max_pivots = zeros
            self._min_pivots = zeros
            return self._probability

        safe_samples = samples[safe_mask]
        max_points = safe_samples.max(axis=0)
        min_points = safe_samples.min(axis=0)
        self._propagated_median = np.median(safe_samples, axis=0)
        ranges = self.value[:, 1] - self.value[:, 0]
        self._max_pivots = (max_points - self.value[:, 0]) / ranges
        self._min_pivots = (min_points - self.value[:, 0]) / ranges

        return self._probability

    def get_children(self):
        """
        Split the node and return its two children.
        """
        if self._children[0] is not None:
            return self._children

        if self._propagated_median is None:
            self.get_probability()

        split_dim, pivot = self._chose_split()
        self.splitted_on = split_dim

        value_1 = self.value.copy()
        value_2 = self.value.copy()
        value_1[split_dim, 1] = pivot
        value_2[split_dim, 0] = pivot

        self._children = [
            Node(
                value=value_1,
                network=self.network,
                depth=self.depth + 1,
                parent=self,
                split_node_heu=self.split_node_heu,
                split_pos_heu=self.split_pos_heu,
                split_test_heu=self.split_test_heu,
                max_depth=self.max_depth,
            ),
            Node(
                value=value_2,
                network=self.network,
                depth=self.depth + 1,
                parent=self,
                split_node_heu=self.split_node_heu,
                split_pos_heu=self.split_pos_heu,
                split_test_heu=self.split_test_heu,
                max_depth=self.max_depth,
            ),
        ]
        return self._children

    def compute_area_size(self) -> float:
        """
        Compute the hyper-rectangle volume for this node.
        """
        return float(np.prod(self.value[:, 1] - self.value[:, 0]))

    @staticmethod
    def _compute_entropy(p: float) -> float:
        p = max(p, 0.0001)
        p = min(p, 0.9999)
        return -p * np.log2(p) - (1 - p) * np.log2(1 - p)

    def expansion_test(self) -> bool:
        """
        Decide whether the node should be split further.
        """
        prob = self.get_probability()
        if prob < 0.01:
            return False
        if self.depth > self.max_depth:
            return False

        if self._children[0] is None:
            self.get_children()

        node_entropy = self._compute_entropy(prob)
        child_a = self._compute_entropy(self._children[0].get_probability())
        child_b = self._compute_entropy(self._children[1].get_probability())
        children_average = 0.5 * (child_a + child_b)

        information_test = children_average < node_entropy
        if self.depth < (self.max_depth * 0.9):
            information_test = True
        if self.split_test_heu != "entropy":
            information_test = True

        return information_test

    def _chose_split(self):
        """
        Select the dimension and pivot for splitting this node.
        """
        if self.split_node_heu == "distr" or self.split_pos_heu == "distr":
            split_dim = None
            pivot = None

            if np.min(self._max_pivots) < 0.9:
                pivot = float(np.min(self._max_pivots))
                split_dim = int(np.argmin(self._max_pivots))

            if np.max(self._min_pivots) > 0.1:
                pivot = float(np.max(self._min_pivots))
                split_dim = int(np.argmax(self._min_pivots))

            if split_dim is not None:
                pivot_value = (
                    pivot * (self.value[split_dim, 1] - self.value[split_dim, 0])
                ) + self.value[split_dim, 0]
                return split_dim, float(pivot_value)

            distances = self.value[:, 1] - self.value[:, 0]
            split_dim = int(np.argmax(distances))
            return split_dim, float(self._propagated_median[split_dim])

        if self.split_node_heu == "rand":
            split_dim = int(np.random.randint(0, self.value.shape[0]))
        elif self.split_node_heu == "size":
            distances = self.value[:, 1] - self.value[:, 0]
            split_dim = int(np.argmax(distances))
        else:
            raise ValueError(f"Invalid split_node_heu: {self.split_node_heu}")

        if self.split_pos_heu == "mean":
            pivot_value = 0.5 * (self.value[split_dim, 0] + self.value[split_dim, 1])
        elif self.split_pos_heu == "median":
            pivot_value = float(self._propagated_median[split_dim])
        else:
            raise ValueError(f"Invalid split_pos_heu: {self.split_pos_heu}")

        return split_dim, float(pivot_value)
