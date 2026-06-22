from __future__ import annotations

from pathlib import Path
from itertools import combinations, product

import numpy as np


def plot_safe_projection(
    areas: np.ndarray,
    context_dim: int,
    full_domain: np.ndarray | None = None,
    context_range: tuple[float, float] = (-1.0, 1.0),
    safety_range: tuple[float, float] = (0.0, 1.0),
    title: str | None = None,
    output_path: str | Path | None = None,
    area_index: int | None = None,
):
    """
    Visualize safe intervals per dimension as vertical bars.

    Safe segments are white, unsafe segments are red, and unavailable regions
    (e.g., safety dims below 0) are gray, with an outline per bar.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch, Rectangle
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting.") from exc

    areas = np.asarray(areas, dtype=np.float32)
    if areas.ndim != 3 or areas.shape[-1] != 2:
        raise ValueError("areas must have shape (N, D, 2).")
    if area_index is not None:
        if area_index < 0 or area_index >= areas.shape[0]:
            raise ValueError("area_index is out of range.")
        areas = areas[area_index : area_index + 1]
        print(f"[plot] area_index={area_index} intervals:")
        for dim, (lo, hi) in enumerate(areas[0]):
            print(f"  dim {dim:02d}: [{lo:.6f}, {hi:.6f}]")

    num_dims = areas.shape[1]
    if not (0 < context_dim < num_dims):
        raise ValueError("context_dim must be between 1 and num_dims-1.")

    if full_domain is not None:
        domain = np.asarray(full_domain, dtype=np.float32)
        if domain.ndim == 3 and domain.shape[0] == 1:
            domain = domain[0]
        if domain.shape != (num_dims, 2):
            raise ValueError("full_domain must have shape (D, 2) or (1, D, 2).")
        domain_low = domain[:, 0]
        domain_high = domain[:, 1]
    else:
        domain_low = np.where(
            np.arange(num_dims) < context_dim, context_range[0], safety_range[0]
        ).astype(np.float32)
        domain_high = np.where(
            np.arange(num_dims) < context_dim, context_range[1], safety_range[1]
        ).astype(np.float32)

    visual_low = float(domain_low.min())
    visual_high = float(domain_high.max())
    bar_width = 0.8

    def merge_intervals(intervals: np.ndarray, tol: float = 1e-9):
        if intervals.size == 0:
            return []
        intervals = intervals[np.argsort(intervals[:, 0])]
        merged = []
        start, end = intervals[0]
        for lo, hi in intervals[1:]:
            if lo <= end + tol:
                end = max(end, hi)
            else:
                merged.append((start, end))
                start, end = lo, hi
        merged.append((start, end))
        return merged

    fig_width = max(10.0, num_dims * 0.18)
    fig, ax = plt.subplots(figsize=(fig_width, 6.0))

    for dim in range(num_dims):
        x0 = dim - bar_width / 2.0
        ax.add_patch(
            Rectangle(
                (x0, visual_low),
                bar_width,
                visual_high - visual_low,
                facecolor="#d9534f",
                edgecolor="none",
            )
        )
        if domain_low[dim] > visual_low:
            ax.add_patch(
                Rectangle(
                    (x0, visual_low),
                    bar_width,
                    domain_low[dim] - visual_low,
                    facecolor="#b0b0b0",
                    edgecolor="none",
                )
            )

        intervals = areas[:, dim, :].copy()
        intervals[:, 0] = np.clip(intervals[:, 0], domain_low[dim], domain_high[dim])
        intervals[:, 1] = np.clip(intervals[:, 1], domain_low[dim], domain_high[dim])
        valid = intervals[:, 0] < intervals[:, 1]
        merged = merge_intervals(intervals[valid])

        for lo, hi in merged:
            ax.add_patch(
                Rectangle(
                    (x0, lo),
                    bar_width,
                    hi - lo,
                    facecolor="white",
                    edgecolor="none",
                )
            )

        ax.add_patch(
            Rectangle(
                (x0, visual_low),
                bar_width,
                visual_high - visual_low,
                facecolor="none",
                edgecolor="black",
                linewidth=0.6,
            )
        )

    ax.set_xlim(-0.5, num_dims - 0.5)
    ax.set_ylim(visual_low, visual_high)
    ax.set_ylabel("value")
    ax.set_yticks([-1.0, 0.0, 1.0])
    ax.set_xticks([])
    ax.set_title(title or "Safe region projection per dimension")
    for spine in ax.spines.values():
        spine.set_visible(False)

    legend_items = [
        Patch(facecolor="white", edgecolor="none", label="safe"),
        Patch(facecolor="#d9534f", edgecolor="none", label="unsafe"),
        Patch(facecolor="#b0b0b0", edgecolor="none", label="not applicable"),
    ]
    ax.legend(handles=legend_items, loc="upper right")

    fig.tight_layout()
    if output_path is not None:
        fig.savefig(str(output_path), dpi=150)
    return fig, ax


def plot_pairwise_projections(
    areas: np.ndarray,
    dims: list[int],
    context_dim: int,
    full_domain: np.ndarray | None = None,
    context_range: tuple[float, float] = (-1.0, 1.0),
    safety_range: tuple[float, float] = (0.0, 1.0),
    grid_size: int = 60,
    title: str | None = None,
    output_path: str | Path | None = None,
    area_index: int | None = None,
):
    """
    Plot pairwise projections of the safe region onto selected dimensions.

    All plots share the same [-1, 1] axes. Regions outside the valid domain
    are shaded gray. Valid but uncovered regions are red (potentially unsafe),
    and covered regions are blue (safe projection).
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting.") from exc

    areas = np.asarray(areas, dtype=np.float32)
    if areas.ndim != 3 or areas.shape[-1] != 2:
        raise ValueError("areas must have shape (N, D, 2).")
    if area_index is not None:
        if area_index < 0 or area_index >= areas.shape[0]:
            raise ValueError("area_index is out of range.")
        areas = areas[area_index : area_index + 1]
        print(f"[plot] pairwise area_index={area_index}")

    num_dims = areas.shape[1]
    for dim in dims:
        if dim < 0 or dim >= num_dims:
            raise ValueError("dims contains out-of-range indices.")
    if not (0 < context_dim < num_dims):
        raise ValueError("context_dim must be between 1 and num_dims-1.")

    if full_domain is not None:
        domain = np.asarray(full_domain, dtype=np.float32)
        if domain.ndim == 3 and domain.shape[0] == 1:
            domain = domain[0]
        if domain.shape != (num_dims, 2):
            raise ValueError("full_domain must have shape (D, 2) or (1, D, 2).")
        domain_low = domain[:, 0]
        domain_high = domain[:, 1]
    else:
        domain_low = np.where(
            np.arange(num_dims) < context_dim, context_range[0], safety_range[0]
        ).astype(np.float32)
        domain_high = np.where(
            np.arange(num_dims) < context_dim, context_range[1], safety_range[1]
        ).astype(np.float32)

    pairs = []
    for i, dim_i in enumerate(dims):
        for dim_j in dims[i + 1 :]:
            pairs.append((dim_i, dim_j))
    if not pairs:
        raise ValueError("dims must contain at least two entries.")

    ncols = min(4, len(pairs))
    nrows = int(np.ceil(len(pairs) / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.0 * ncols, 4.0 * nrows))
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    axes = axes.flatten()

    cmap = ListedColormap(["#b0b0b0", "#d9534f", "#6baed6"])
    axis_low = -1.0
    axis_high = 1.0

    for ax, (dim_i, dim_j) in zip(axes, pairs):
        low_i, high_i = domain_low[dim_i], domain_high[dim_i]
        low_j, high_j = domain_low[dim_j], domain_high[dim_j]
        x_edges = np.linspace(axis_low, axis_high, grid_size + 1)
        y_edges = np.linspace(axis_low, axis_high, grid_size + 1)
        x_centers = (x_edges[:-1] + x_edges[1:]) * 0.5
        y_centers = (y_edges[:-1] + y_edges[1:]) * 0.5
        xx, yy = np.meshgrid(x_centers, y_centers)
        valid = (xx >= low_i) & (xx <= high_i) & (yy >= low_j) & (yy <= high_j)
        occupancy = np.zeros((grid_size, grid_size), dtype=np.uint8)
        occupancy[valid] = 1

        for rect in areas:
            lo_i, hi_i = rect[dim_i]
            lo_j, hi_j = rect[dim_j]
            lo_i = max(lo_i, low_i, axis_low)
            hi_i = min(hi_i, high_i, axis_high)
            lo_j = max(lo_j, low_j, axis_low)
            hi_j = min(hi_j, high_j, axis_high)
            if hi_i <= lo_i or hi_j <= lo_j:
                continue

            ix0 = np.searchsorted(x_edges, lo_i, side="right") - 1
            ix1 = np.searchsorted(x_edges, hi_i, side="left")
            iy0 = np.searchsorted(y_edges, lo_j, side="right") - 1
            iy1 = np.searchsorted(y_edges, hi_j, side="left")
            ix0 = max(ix0, 0)
            iy0 = max(iy0, 0)
            ix1 = min(ix1, grid_size)
            iy1 = min(iy1, grid_size)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            occupancy[iy0:iy1, ix0:ix1] = 2

        ax.imshow(
            occupancy,
            origin="lower",
            extent=(axis_low, axis_high, axis_low, axis_high),
            cmap=cmap,
            vmin=0,
            vmax=2,
            interpolation="nearest",
        )
        ax.set_title(f"d{dim_i} vs d{dim_j}")
        ax.set_xticks([-1.0, 0.0, 1.0])
        ax.set_yticks([-1.0, 0.0, 1.0])

    for ax in axes[len(pairs) :]:
        ax.axis("off")

    legend_items = [
        Patch(facecolor="#6baed6", edgecolor="none", label="safe projection"),
        Patch(facecolor="#d9534f", edgecolor="none", label="potentially unsafe"),
        Patch(facecolor="#b0b0b0", edgecolor="none", label="not applicable"),
    ]
    fig.legend(
        handles=legend_items,
        loc="lower right",
        bbox_to_anchor=(0.985, 0.02),
        fontsize=12,
        frameon=True,
        handlelength=2.4,
        labelspacing=0.6,
        borderpad=0.8,
    )

    fig.suptitle(title or "Pairwise safe projections (fixed range)")
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(str(output_path), dpi=150)
    return fig, axes


def plot_ranked_pairwise_unsafe(
    areas: np.ndarray,
    context_dim: int,
    domain_rectangles: np.ndarray | None = None,
    dims: list[int] | None = None,
    num_samples: int = 100_000,
    grid_size: int = 40,
    top_k: int = 6,
    min_bin_count: int = 20,
    unsafe_rate_threshold: float = 0.2,
    seed: int = 0,
    title: str | None = None,
    output_path: str | Path | None = None,
):
    """
    Rank and plot pairwise projections that exhibit the most unsafe regions.

    Bins are colored blue when mostly safe, red when unsafe rate is high, and
    gray when outside the valid domain (or under-sampled).
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting.") from exc

    areas = np.asarray(areas, dtype=np.float32)
    if areas.ndim != 3 or areas.shape[-1] != 2:
        raise ValueError("areas must have shape (N, D, 2).")
    num_dims = areas.shape[1]
    if not (0 < context_dim < num_dims):
        raise ValueError("context_dim must be between 1 and num_dims-1.")

    if dims is None:
        dims = list(range(num_dims))
    for dim in dims:
        if dim < 0 or dim >= num_dims:
            raise ValueError("dims contains out-of-range indices.")

    def union_rectangles(rects):
        rects = list(rects)
        if not rects:
            return []
        dims = len(rects[0])
        coords = [[] for _ in range(dims)]
        for rect in rects:
            for dim in range(dims):
                coords[dim].extend([rect[dim][0], rect[dim][1]])
        coords = [sorted(set(c)) for c in coords]

        cells = []
        for idxs in product(*[range(len(c) - 1) for c in coords]):
            cells.append([[coords[d][i], coords[d][i + 1]] for d, i in enumerate(idxs)])

        def contains(outer, inner):
            return all(
                il >= ol and ih <= oh for (ol, oh), (il, ih) in zip(outer, inner)
            )

        return [cell for cell in cells if any(contains(r, cell) for r in rects)]

    def sample_from_rectangles(rects, samples, rng):
        rects = np.asarray(rects, dtype=np.float32)
        if rects.ndim == 2:
            rects = rects[None, ...]
        volumes = np.prod(rects[:, :, 1] - rects[:, :, 0], axis=1)
        probs = volumes / volumes.sum()
        counts = rng.multinomial(samples, probs)
        out = np.empty((counts.sum(), rects.shape[1]), dtype=np.float32)
        idx = 0
        for rect, count in zip(rects, counts):
            if count == 0:
                continue
            lo = rect[:, 0]
            hi = rect[:, 1]
            block = rng.uniform(lo, hi, size=(count, rect.shape[0])).astype(np.float32)
            out[idx : idx + count] = block
            idx += count
        return out

    if domain_rectangles is not None:
        domain_rectangles = union_rectangles(domain_rectangles)
    else:
        domain_rectangles = [
            [
                [-1.0, 1.0] if i < context_dim else [0.0, 1.0]
                for i in range(num_dims)
            ]
        ]
    domain_rectangles = np.asarray(domain_rectangles, dtype=np.float32)

    rng = np.random.default_rng(seed)
    samples = sample_from_rectangles(domain_rectangles, num_samples, rng)

    safe_mask = np.zeros((samples.shape[0],), dtype=bool)
    for rect in areas:
        pending = ~safe_mask
        if not np.any(pending):
            break
        within = np.all(
            (samples[pending] >= rect[:, 0]) & (samples[pending] <= rect[:, 1]),
            axis=1,
        )
        safe_mask[pending] = within
    unsafe_mask = ~safe_mask

    axis_low = -1.0
    axis_high = 1.0
    bins = grid_size
    bin_idx = np.floor(
        (samples - axis_low) / (axis_high - axis_low) * bins
    ).astype(np.int32)
    bin_idx = np.clip(bin_idx, 0, bins - 1)

    domain_low = np.array(
        [axis_low if i < context_dim else 0.0 for i in range(num_dims)],
        dtype=np.float32,
    )
    domain_high = np.array(
        [axis_high if i < context_dim else 1.0 for i in range(num_dims)],
        dtype=np.float32,
    )

    x_centers = np.linspace(axis_low, axis_high, bins + 1)
    x_centers = (x_centers[:-1] + x_centers[1:]) * 0.5
    xx, yy = np.meshgrid(x_centers, x_centers)

    pair_scores = []
    for dim_i, dim_j in combinations(dims, 2):
        idx = bin_idx[:, dim_i] * bins + bin_idx[:, dim_j]
        total = np.bincount(idx, minlength=bins * bins)
        unsafe = np.bincount(idx[unsafe_mask], minlength=bins * bins)
        total = total.astype(np.float32)
        unsafe = unsafe.astype(np.float32)
        unsafe_rate = np.zeros_like(total)
        nonzero = total > 0
        unsafe_rate[nonzero] = unsafe[nonzero] / total[nonzero]

        valid = (
            (xx >= domain_low[dim_i])
            & (xx <= domain_high[dim_i])
            & (yy >= domain_low[dim_j])
            & (yy <= domain_high[dim_j])
        ).reshape(-1)
        mask = valid & (total >= min_bin_count)
        if np.any(mask):
            max_rate = float(np.max(unsafe_rate[mask]))
            frac_red = float(np.mean(unsafe_rate[mask] >= unsafe_rate_threshold))
        else:
            max_rate = 0.0
            frac_red = 0.0
        pair_scores.append((max_rate, frac_red, dim_i, dim_j))

    pair_scores.sort(reverse=True)
    top_pairs = pair_scores[:top_k]

    print("[plot] top pairwise unsafe scores:")
    for max_rate, frac_red, dim_i, dim_j in top_pairs:
        print(
            f"  d{dim_i} vs d{dim_j}: max_unsafe={max_rate:.2f}, "
            f"red_bins={frac_red:.2f}"
        )

    ncols = min(3, len(top_pairs))
    nrows = int(np.ceil(len(top_pairs) / ncols))
    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols, figsize=(4.2 * ncols, 4.2 * nrows)
    )
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    axes = axes.flatten()

    cmap = ListedColormap(["#b0b0b0", "#d9534f", "#6baed6"])

    for ax, (_, _, dim_i, dim_j) in zip(axes, top_pairs):
        idx = bin_idx[:, dim_i] * bins + bin_idx[:, dim_j]
        total = np.bincount(idx, minlength=bins * bins).astype(np.float32)
        unsafe = np.bincount(idx[unsafe_mask], minlength=bins * bins).astype(np.float32)
        unsafe_rate = np.zeros_like(total)
        nonzero = total > 0
        unsafe_rate[nonzero] = unsafe[nonzero] / total[nonzero]

        valid = (
            (xx >= domain_low[dim_i])
            & (xx <= domain_high[dim_i])
            & (yy >= domain_low[dim_j])
            & (yy <= domain_high[dim_j])
        ).reshape(-1)
        mask = valid & (total >= min_bin_count)

        occ = np.zeros((bins * bins,), dtype=np.uint8)
        occ[valid] = 1
        occ[mask & (unsafe_rate < unsafe_rate_threshold)] = 2
        occ = occ.reshape((bins, bins))

        ax.imshow(
            occ,
            origin="lower",
            extent=(axis_low, axis_high, axis_low, axis_high),
            cmap=cmap,
            vmin=0,
            vmax=2,
            interpolation="nearest",
        )
        ax.set_title(f"d{dim_i} vs d{dim_j}")
        ax.set_xticks([-1.0, 0.0, 1.0])
        ax.set_yticks([-1.0, 0.0, 1.0])

    for ax in axes[len(top_pairs) :]:
        ax.axis("off")

    legend_items = [
        Patch(facecolor="#6baed6", edgecolor="none", label="mostly safe"),
        Patch(facecolor="#d9534f", edgecolor="none", label="potentially unsafe"),
        Patch(facecolor="#b0b0b0", edgecolor="none", label="not applicable"),
    ]
    fig.legend(
        handles=legend_items,
        loc="lower right",
        bbox_to_anchor=(0.985, 0.02),
        fontsize=12,
        frameon=True,
        handlelength=2.4,
        labelspacing=0.6,
        borderpad=0.8,
    )

    fig.suptitle(title or "Ranked pairwise unsafe projections")
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(str(output_path), dpi=150)
    return fig, axes
