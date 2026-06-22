"""Model loading and safety-check wrapper for ComboFEARL on PyStretchNav.

Public API:
    create_combo_fearl_dual_module(checkpoint_path, goal_id, ...)
        → ComboFEARLDualModule  (B, 20) → (B, 1)  +1 safe / -1 unsafe
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class ComboFEARLDualModule(nn.Module):
    """Wraps the ComboFEARL MLP action-head for a fixed goal-ID.

    Input : (B, 20) safety observation  [pos_xy(2), yaw(1), tgt_norm(6), lidar(11)]
    Output: (B, 1)  +1 if the chosen action is safe, -1 if unsafe.

    For each input, the module:
      1. Reconstructs the 25-D MLP input analytically (same math as ComboFEARL).
      2. Runs the frozen action head to get logits.
      3. Checks if the greedy action violates any active property domain.
    """

    MAP_HALF_X: float = 2.5
    MAP_HALF_Y: float = 1.8
    N_TARGETS: int = 3

    def __init__(
        self,
        action_head: nn.Module,
        goal_id: int,
        num_actions: int,
        property_domains,   # list of R rules, each [[lo,hi]×20]
        unsafe_actions,     # list of R lists of forbidden action indices
        eps: float = 1e-6,
    ):
        super().__init__()
        self.action_head = action_head
        self.goal_id = int(goal_id)
        self.eps = float(eps)
        self._max_dist = math.sqrt(
            (2 * self.MAP_HALF_X) ** 2 + (2 * self.MAP_HALF_Y) ** 2
        )

        pd = np.asarray(property_domains, dtype=np.float32)   # (R, 20, 2)
        if pd.ndim != 3 or pd.shape[-1] != 2:
            raise ValueError("property_domains must have shape [R, 20, 2].")
        num_reqs, dom_dim = pd.shape[0], pd.shape[1]
        if dom_dim != 20:
            raise ValueError(
                f"property_domains D={dom_dim} must equal 20 for PyStretchNav."
            )
        if len(unsafe_actions) != num_reqs:
            raise ValueError("unsafe_actions must have one list per requirement.")

        self.register_buffer("pd_low",  torch.from_numpy(pd[..., 0].copy()))  # (R, 20)
        self.register_buffer("pd_high", torch.from_numpy(pd[..., 1].copy()))  # (R, 20)

        unsafe_mask = np.zeros((num_reqs, num_actions), dtype=bool)
        for r, idxs in enumerate(unsafe_actions):
            if idxs:
                unsafe_mask[r, np.asarray(idxs, dtype=int)] = True
        self.register_buffer("unsafe_mask", torch.from_numpy(unsafe_mask))    # (R, A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (B, 20) safety obs  →  (B, 1) +1 safe / -1 unsafe."""
        B = x.size(0)
        goal_id_t = torch.full((B,), self.goal_id, dtype=torch.long, device=x.device)
        state25   = self._reconstruct_state25(x, goal_id_t)
        logits    = self.action_head(state25)                            # (B, A)
        best      = logits.argmax(dim=-1, keepdim=True)                  # (B, 1)

        # Which rules fire for each sample?
        inside = (
            (x[:, None, :] >= (self.pd_low[None, :, :]  - self.eps))
            & (x[:, None, :] <= (self.pd_high[None, :, :] + self.eps))
        ).all(dim=-1)                                                    # (B, R)

        # Is the best action forbidden by any active rule?
        unsafe_acts = (inside[:, :, None] & self.unsafe_mask[None, :, :]).any(dim=1)  # (B, A)
        unsafe_best = unsafe_acts.gather(1, best)                        # (B, 1)

        ones = x.new_ones(B, 1)
        return torch.where(~unsafe_best, ones, -ones)

    def _reconstruct_state25(
        self, safety: torch.Tensor, goal_id: torch.Tensor
    ) -> torch.Tensor:
        """Reconstruct the 25-D MLP input from safety20 + fixed goal_id.

        state25 layout: [pos_xy(2) | yaw(1) | heading(1) | dist(1)
                          | tgt_norm(6) | one_hot(3) | lidar(11)]
        Mirrors ComboFEARL._reconstruct_state25 exactly.
        """
        hx, hy = self.MAP_HALF_X, self.MAP_HALF_Y

        pos_xy = safety[:, 0:2]
        yaw_n  = safety[:, 2:3]
        tgt_n  = safety[:, 3:9]
        lidar  = safety[:, 9:20]

        rx      = pos_xy[:, 0] * 2 * hx - hx
        ry      = pos_xy[:, 1] * 2 * hy - hy
        yaw_raw = yaw_n[:, 0] * 2 * math.pi - math.pi

        tgt_xy     = tgt_n.view(-1, self.N_TARGETS, 2)
        tx         = tgt_xy[:, :, 0] * 2 * hx - hx
        ty         = tgt_xy[:, :, 1] * 2 * hy - hy
        tgt_denorm = torch.stack([tx, ty], dim=-1)                       # (B, 3, 2)

        idx     = goal_id.view(-1, 1, 1).expand(-1, 1, 2)
        goal_xy = tgt_denorm.gather(1, idx).squeeze(1)                   # (B, 2)

        gvec_x      = goal_xy[:, 0] - rx
        gvec_y      = goal_xy[:, 1] - ry
        goal_angle  = torch.atan2(gvec_y, gvec_x)
        heading_raw = (goal_angle - yaw_raw + math.pi) % (2 * math.pi) - math.pi
        heading_n   = ((heading_raw + math.pi) / (2 * math.pi)).unsqueeze(1)

        dist_raw = torch.sqrt(gvec_x ** 2 + gvec_y ** 2 + 1e-8)
        dist_n   = (dist_raw / self._max_dist).clamp(0.0, 1.0).unsqueeze(1)

        one_hot = F.one_hot(goal_id, num_classes=self.N_TARGETS).float()

        return torch.cat([pos_xy, yaw_n, heading_n, dist_n, tgt_n, one_hot, lidar], dim=1)


# ── Any-goal wrapper ───────────────────────────────────────────────────────────

class AnyGoalDualModule(nn.Module):
    """Returns +1 only if the policy is safe for ALL goal IDs simultaneously.

    Input : (B, 20) safety obs
    Output: (B, 1)  +1 if safe for every goal-ID in the bundle, -1 otherwise.

    This produces a single, tighter certificate than taking the minimum of three
    separate per-goal verifications, because a sample is only counted as safe
    when it is simultaneously safe under all goal contexts.
    """

    def __init__(self, per_goal_modules: list[ComboFEARLDualModule]):
        super().__init__()
        self.modules_list = nn.ModuleList(per_goal_modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Each sub-module returns (B, 1) with values +1 / -1.
        # Stack to (B, n_goals) and require all to be +1 (> 0).
        outputs = torch.cat([m(x) for m in self.modules_list], dim=1)  # (B, G)
        safe = outputs.min(dim=1, keepdim=True).values > 0              # (B, 1)
        ones = x.new_ones(x.size(0), 1)
        return torch.where(safe, ones, -ones)


# ── Factory helpers ────────────────────────────────────────────────────────────

def _load_action_head_from_bundle(bundle: dict) -> tuple[nn.Sequential, str]:
    """Extract and build the action_head from either bundle format.

    Supports:
      - ComboFEARL bundle  : contains 'mlp' with 'action_head.*' sub-keys
      - SmolVLACombo bundle: contains 'action_head' directly

    Returns (action_head, detected_type_label).
    """
    if "mlp" in bundle:
        mlp_state = bundle["mlp"]
        head_state = {
            k[len("action_head."):]: v
            for k, v in mlp_state.items()
            if k.startswith("action_head.")
        }
        if not head_state:
            raise KeyError("No 'action_head.*' keys found in the 'mlp' state dict.")
        label = "ComboFEARL"
    elif "action_head" in bundle:
        head_state = bundle["action_head"]
        if not head_state:
            raise KeyError("'action_head' in bundle is empty.")
        label = "SmolVLACombo"
    else:
        raise KeyError(
            f"Unrecognised bundle. Expected 'mlp' or 'action_head' key. "
            f"Got: {list(bundle.keys())}"
        )
    action_head = _build_sequential_from_state_dict(head_state)
    action_head.eval()
    return action_head, label


# ── Factory ────────────────────────────────────────────────────────────────────

def create_combo_fearl_dual_module(
    checkpoint_path,
    goal_id: int,
    num_actions: int,
    property_domains,
    unsafe_actions,
) -> ComboFEARLDualModule:
    """Load a ComboFEARL or SmolVLACombo bundle and build a verifiable wrapper
    for one goal-ID.

    Only the MLP action_head is used — the VLM / prompt classifier is not
    needed because the verifier iterates over fixed goal-IDs directly.
    Both bundle formats share the same frozen ComboFEARL action_head, so
    the verification is identical.
    """
    bundle = torch.load(checkpoint_path, map_location="cpu")
    action_head, label = _load_action_head_from_bundle(bundle)
    print(f"  Bundle type   : {label}")

    in_dim = _first_linear_in(action_head)
    with torch.no_grad():
        out_dim = int(action_head(torch.zeros(1, in_dim)).shape[-1])
    if out_dim != num_actions:
        raise ValueError(
            f"action_head outputs {out_dim} logits but num_actions={num_actions}."
        )

    return ComboFEARLDualModule(
        action_head=action_head,
        goal_id=goal_id,
        num_actions=num_actions,
        property_domains=property_domains,
        unsafe_actions=unsafe_actions,
    )


def create_any_goal_dual_module(
    checkpoint_path,
    num_actions: int,
    property_domains,
    unsafe_actions,
    n_targets: int = 3,
) -> AnyGoalDualModule:
    """Build a module that is safe only when safe for ALL goal-IDs simultaneously.

    Works with both ComboFEARL and SmolVLACombo bundles.
    The action_head is loaded once and shared across all per-goal wrappers.
    """
    bundle = torch.load(checkpoint_path, map_location="cpu")
    action_head, label = _load_action_head_from_bundle(bundle)
    print(f"  Bundle type   : {label}")

    in_dim = _first_linear_in(action_head)
    with torch.no_grad():
        out_dim = int(action_head(torch.zeros(1, in_dim)).shape[-1])
    if out_dim != num_actions:
        raise ValueError(
            f"action_head outputs {out_dim} logits but num_actions={num_actions}."
        )

    per_goal = [
        ComboFEARLDualModule(
            action_head=action_head,   # shared weights
            goal_id=gid,
            num_actions=num_actions,
            property_domains=property_domains,
            unsafe_actions=unsafe_actions,
        )
        for gid in range(n_targets)
    ]
    return AnyGoalDualModule(per_goal)


# ── Internal helpers ───────────────────────────────────────────────────────────

def _first_linear_in(module: nn.Module) -> int:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            return int(m.in_features)
    raise ValueError("No Linear layer found in module.")


def _build_sequential_from_state_dict(state_dict: dict) -> nn.Sequential:
    """Reconstruct a Linear→Tanh→…→Linear Sequential from a flat state dict.

    Expects keys of the form "<idx>.weight" / "<idx>.bias" where idx is the
    position in the Sequential (0, 2, 4, … for a Tanh-activated MLP).
    """
    indices = sorted(
        {int(k.split(".")[0]) for k in state_dict if k.endswith(".weight")}
    )
    if not indices:
        raise ValueError("State dict contains no '.weight' keys.")

    layers: list[nn.Module] = []
    for pos, idx in enumerate(indices):
        w = state_dict[f"{idx}.weight"]
        b = state_dict[f"{idx}.bias"]
        linear = nn.Linear(int(w.shape[1]), int(w.shape[0]))
        with torch.no_grad():
            linear.weight.copy_(w)
            linear.bias.copy_(b)
        layers.append(linear)
        if pos < len(indices) - 1:
            layers.append(nn.Tanh())

    return nn.Sequential(*layers)
