from __future__ import annotations

from itertools import product

import numpy as np
import torch
from scripts.node import Node

np.random.seed(2)


class eProVe:
    """
    Epsilon-ProVe verifier over axis-aligned boxes.

    It builds a tree of sub-rectangles inside the property domains and
    estimates a lower bound on safety relative to the property union.
    """

    def __init__(
        self,
        network,
        properties_domain,
        point_cloud,
        split_node_heu: str = "distr",
        split_pos_heu: str = "distr",
        split_test_heu: str = "none",
        max_depth: int = 16,
    ):
        self.network = network
        property_domains = self.union_rectangles(properties_domain)
        self.properties_domain = np.asarray(property_domains, dtype=np.float32)
        self.point_cloud = int(point_cloud)
        self.max_depth = int(max_depth)

        # Validate every rectangle is proper before building the tree.
        self._check_proper_domains(self.properties_domain)

        # Heuristic definition
        # --> ["rand", "size", "distr"]
        self.split_node_heu = split_node_heu
        # --> ["median", "mean", "distr"]
        self.split_pos_heu = split_pos_heu
        # --> ["entropy", "none"]
        self.split_test_heu = split_test_heu

        error_msg = "Invalid heuristic, check NewProve.py"
        assert self.split_node_heu in ["rand", "size", "distr"], error_msg
        assert self.split_pos_heu in ["median", "mean", "distr"], error_msg
        assert self.split_test_heu in ["entropy", "none"], error_msg
        if self.split_node_heu == "distr" or self.split_pos_heu == "distr":
            assert self.split_node_heu == "distr" and self.split_pos_heu == "distr", (
                error_msg
            )

        self._time_out_cycle = 25

        # Build a root node for each property rectangle.
        self.roots = [
            Node(
                value=dom,
                network=self.network,
                split_node_heu=self.split_node_heu,
                split_pos_heu=self.split_pos_heu,
                split_test_heu=self.split_test_heu,
                max_depth=self.max_depth,
            )
            for dom in self.properties_domain
        ]

    def verify(self):
        """
        Run the tree-based verification process.

        Returns
        -------
        safe_rate : float
            Lower bound on the safe portion of the property union.
        info : dict
            Safe areas and search depth metadata.
        """
        frontier = list(self.roots)
        safe_areas = []
        depth_reached = -1

        for depth in range(self._time_out_cycle):
            if not frontier:
                break
            depth_reached = depth
            print(f"depth: {depth} (len-frontier {len(frontier)})")

            next_frontier = []
            for node in frontier:
                if node.get_probability(self.point_cloud) == 1:
                    safe_areas.append(node)
                    continue

                if node.expansion_test():
                    next_frontier.extend(node.get_children())

            frontier = next_frontier

        def _log_area(rect: np.ndarray) -> float:
            widths = rect[:, 1] - rect[:, 0]
            return float(np.sum(np.log(widths)))

        def _logsumexp(values: list[float]) -> float:
            if not values:
                return -np.inf
            arr = np.asarray(values, dtype=np.float64)
            m = float(arr.max())
            return m + float(np.log(np.sum(np.exp(arr - m))))

        safe_logs = [_log_area(area.value) for area in safe_areas]
        total_logs = [_log_area(root.value) for root in self.roots]
        safe_log = _logsumexp(safe_logs)
        total_log = _logsumexp(total_logs)
        safe_rate = (
            float(np.exp(safe_log - total_log)) if np.isfinite(safe_log) else 0.0
        )

        info = {
            "areas": np.array([area.value for area in safe_areas]),
            "areas-number": len(safe_areas),
            "depth-reached": depth_reached,
        }
        return safe_rate, info

    def estimate_safe_rate(self, points: int = 1_000_000) -> float:
        """
        Monte-Carlo estimate of the safe rate over the property union.
        """
        domains = self.properties_domain
        widths = domains[:, :, 1] - domains[:, :, 0]
        log_volumes = np.sum(np.log(widths), axis=1)
        log_volumes -= log_volumes.max()
        probs = np.exp(log_volumes)
        probs /= probs.sum()
        counts = np.random.multinomial(points, probs)

        # Ensure each rectangle gets at least one point.
        counts[counts == 0] = 1
        points = int(counts.sum())

        dim = domains.shape[1]
        samples = np.empty((points, dim), dtype=np.float32)
        idx = 0
        for dom, count in zip(domains, counts):
            if count == 0:
                continue
            lo = dom[:, 0]
            hi = dom[:, 1]
            block = np.random.uniform(lo, hi, size=(count, dim)).astype(np.float32)
            samples[idx : idx + count] = block
            idx += count

        network_input = torch.from_numpy(samples).float()
        network_output = self.network(network_input).detach().numpy()
        return np.where(network_output > 0)[0].shape[0] / points

    def _check_proper_domains(self, domains, eps: float = 0.0):
        """
        Ensure every rectangle is proper: all sides > 0.
        domains: array-like of shape (num_properties, num_dimensions, 2)
        """
        for i, rect in enumerate(domains):
            for j, (lo, hi) in enumerate(rect):
                if hi - lo <= eps:
                    raise ValueError(
                        f"Rectangle {i}, dimension {j} not proper: [{lo}, {hi}], "
                        f"please ensure all dimensions have size > {eps}"
                    )
        return True

    @staticmethod
    def union_rectangles(rects):
        """
        rects: list of rectangles, each [[lo1, hi1], [lo2, hi2], ...]
            all sides must be strictly > 0 (checked separately).
        Returns: list of disjoint rectangles covering the union.
        """
        dims = len(rects[0])

        # Collect unique coordinates for each dimension.
        coords = [[] for _ in range(dims)]
        for rect in rects:
            for dim in range(dims):
                coords[dim].extend([rect[dim][0], rect[dim][1]])
        coords = [sorted(set(c)) for c in coords]

        # Enumerate all disjoint candidate cells.
        cells = []
        for idxs in product(*[range(len(c) - 1) for c in coords]):
            cells.append([[coords[d][i], coords[d][i + 1]] for d, i in enumerate(idxs)])

        def contains(outer, inner):
            return all(
                il >= ol and ih <= oh for (ol, oh), (il, ih) in zip(outer, inner)
            )

        return [cell for cell in cells if any(contains(r, cell) for r in rects)]
