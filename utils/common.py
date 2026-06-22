"""Shared data utilities used across train.py, gif.py, and debug.py."""

from __future__ import annotations

import numpy as np
import torch


def obs_to_tensors(
    obs: dict,
    device: torch.device,
    keys: list[str] | None = None,
    skip: tuple[str, ...] = ("image",),
) -> dict:
    """Convert numpy arrays in an obs dict to float32 tensors.

    keys: if provided, only convert those keys.
    skip: keys to always exclude (default: image — large and unused by MLP/MicroFEARL).
    """
    return {
        k: torch.as_tensor(v, dtype=torch.float32).to(device)
        for k, v in obs.items()
        if isinstance(v, np.ndarray)
        and k not in skip
        and (keys is None or k in keys)
    }


def extract_success(info: dict, done_mask: np.ndarray) -> np.ndarray:
    """Return a bool array of per-env episode success (compatible with both envs)."""
    if "final_info" in info:
        raw = np.asarray(info["final_info"]["success"], dtype=np.float32)
    else:
        raw = np.asarray(info["success"], dtype=np.float32)
    return (raw > 0) & done_mask
