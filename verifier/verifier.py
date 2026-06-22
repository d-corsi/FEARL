"""Verifier for ComboFEARL on PyStretchNav.

Runs eProVe to bound the provably-safe fraction of the 20-D safety-obs space.
Requirements are read directly from shielding/requirements.yaml.

Default mode (no --goal-id): certifies states that are safe for ANY active goal.
  The verifier checks all three goal-IDs simultaneously — a state is only counted
  as safe if the policy respects the safety constraints for every possible target.

Per-goal mode (--goal-id N): certifies safety assuming a fixed goal N (0/1/2).

Usage:
    # any-goal certificate (default, recommended)
    python verifier/verifier.py

    # per-goal certificate for goal 1
    python verifier/verifier.py --goal-id 1

    # custom parameters
    python verifier/verifier.py --point-cloud 2000 --max-depth 10

    # different checkpoint
    python verifier/verifier.py --checkpoint checkpoints/ComboFEARL_pystretch.pth
"""

import argparse
import time
from pathlib import Path

import numpy as np
import yaml
from scripts.eProVe import eProVe
from scripts.utilities import (
    create_any_goal_dual_module,
    create_combo_fearl_dual_module,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REQUIREMENTS = REPO_ROOT / "shielding" / "requirements.yaml"
DEFAULT_CHECKPOINT = "checkpoints/ComboFEARL_pystretch.pth"

# Full domain of the 20-D safety observation for PyStretchNav:
#   dims 0-8  (pos_xy, yaw, targets_xy) : normalised to [0, 1]
#   dims 9-19 (lidar_1..11)             : raw range     [0, 3]
_FULL_DOMAIN = [[[0.0, 1.0]] * 9 + [[0.0, 3.0]] * 11]  # one 20-D rectangle

# ── ANSI colours ──────────────────────────────────────────────────────────────
_GREEN = "\033[92m"
_YELLOW = "\033[93m"
_RED = "\033[91m"
_CYAN = "\033[96m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


def _colour(pct: float) -> str:
    return _GREEN if pct >= 70 else (_YELLOW if pct >= 40 else _RED)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _resolve_checkpoint(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else REPO_ROOT / p


def _load_requirements(path: Path) -> tuple[list, list, int]:
    """Return (active_property_domains, active_unsafe_actions, num_actions).

    Inactive placeholder rules (empty unsafe_actions list) are skipped.
    """
    with path.open() as f:
        req = yaml.safe_load(f)

    active_pd: list = []
    active_ua: list = []
    for domain, unsafe in zip(req["property_domains"], req["unsafe_actions"]):
        if unsafe:
            active_pd.append([list(b) for b in domain["safety_bounds"]])
            active_ua.append(list(unsafe))

    return active_pd, active_ua, int(req["num_actions"])


def _print_results(
    label: str,
    lower_bound_safe: float,
    real_value: float,
    info: dict,
    elapsed: float,
    point_cloud: int,
    ratio: float,
) -> None:
    tolerance = (1 - ratio) * 100
    confidence = (1 - ratio**point_cloud) ** info["areas-number"]
    est_error = abs(real_value - lower_bound_safe) / max(real_value, 1e-12)
    c_lb = _colour(lower_bound_safe * 100)
    c_rv = _colour(real_value * 100)
    c_cf = _GREEN if confidence >= 0.999 else (_YELLOW if confidence >= 0.99 else _RED)
    print()
    print(f"  {_BOLD}{_CYAN}{label}{_RESET}")
    print(f"  Provably safe portion  : {c_lb}{lower_bound_safe * 100:5.4f}%{_RESET}")
    print(f"  Point cloud size       : {point_cloud}")
    print(f"  Time                   : {elapsed:3.1f} s")
    print(f"  Number areas           : {info['areas-number']}")
    print(f"  Depth reached          : {info['depth-reached']}")
    print(f"  Real safe portion      : {c_rv}{real_value * 100:5.4f}%{_RESET}")
    print(f"  Error                  : {est_error * 100:4.2f}%")
    print()
    print(f"  {_BOLD}Soundness guarantee{_RESET}")
    print(
        f"  ┌─ Tolerance  : each certified area contains at most"
        f" {_BOLD}{tolerance:.2f}%{_RESET} unsafe states"
    )
    print(
        f"  └─ Confidence : {c_cf}{_BOLD}{confidence * 100:.6f}%{_RESET}"
        f" probability the tolerance holds for ALL {info['areas-number']} certified areas"
    )


# ── Core verification ─────────────────────────────────────────────────────────


def run_any_goal_verification(
    checkpoint_path: Path,
    property_domains: list,
    unsafe_actions: list,
    num_actions: int,
    point_cloud: int,
    max_depth: int,
    ratio: float,
) -> tuple[float, dict]:
    """Certify safety for any goal simultaneously (default mode)."""
    network = create_any_goal_dual_module(
        checkpoint_path=checkpoint_path,
        num_actions=num_actions,
        property_domains=property_domains,
        unsafe_actions=unsafe_actions,
    )
    t0 = time.time()
    prover = eProVe(network, _FULL_DOMAIN, point_cloud, max_depth=max_depth)
    real_value = prover.estimate_safe_rate()
    lower_bound_safe, info = prover.verify()
    elapsed = time.time() - t0
    _print_results(
        "Any goal (all IDs simultaneously)",
        lower_bound_safe,
        real_value,
        info,
        elapsed,
        point_cloud,
        ratio,
    )
    return lower_bound_safe, info


def run_per_goal_verification(
    checkpoint_path: Path,
    goal_id: int,
    property_domains: list,
    unsafe_actions: list,
    num_actions: int,
    point_cloud: int,
    max_depth: int,
    ratio: float,
) -> tuple[float, dict]:
    """Certify safety assuming a fixed goal-ID."""
    network = create_combo_fearl_dual_module(
        checkpoint_path=checkpoint_path,
        goal_id=goal_id,
        num_actions=num_actions,
        property_domains=property_domains,
        unsafe_actions=unsafe_actions,
    )
    t0 = time.time()
    prover = eProVe(network, _FULL_DOMAIN, point_cloud, max_depth=max_depth)
    real_value = prover.estimate_safe_rate()
    lower_bound_safe, info = prover.verify()
    elapsed = time.time() - t0
    _print_results(
        f"Goal ID {goal_id}",
        lower_bound_safe,
        real_value,
        info,
        elapsed,
        point_cloud,
        ratio,
    )
    return lower_bound_safe, info


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify ComboFEARL safety on PyStretchNav via eProVe."
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help=f"Path to ComboFEARL .pth bundle (default: {DEFAULT_CHECKPOINT}).",
    )
    parser.add_argument(
        "--goal-id",
        type=int,
        default=None,
        choices=[0, 1, 2],
        dest="goal_id",
        help=(
            "Fix a specific goal ID (0, 1, or 2) for per-goal verification. "
            "Default: certify safety for any goal simultaneously."
        ),
    )
    parser.add_argument(
        "--point-cloud",
        type=int,
        default=1000,
        dest="point_cloud",
        help="Samples per node for the Monte-Carlo safety estimate (default: 1000).",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=16,
        dest="max_depth",
        help="Maximum tree depth for eProVe (default: 16).",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.98,
        help="Soundness ratio (default: 0.98).",
    )
    parser.add_argument(
        "--requirements",
        type=Path,
        default=DEFAULT_REQUIREMENTS,
        help="Path to requirements YAML (default: shielding/requirements.yaml).",
    )
    args = parser.parse_args()

    checkpoint_path = _resolve_checkpoint(args.checkpoint)
    property_domains, unsafe_actions, num_actions = _load_requirements(
        args.requirements
    )

    mode = f"goal {args.goal_id}" if args.goal_id is not None else "any goal"
    print(f"\n{'=' * 60}")
    print("  ComboFEARL Verifier — PyStretchNav")
    print(f"  Checkpoint  : {args.checkpoint}")
    print(f"  Active rules: {len(property_domains)}")
    print(f"  Mode        : {mode}")
    print(
        f"  Point cloud : {args.point_cloud}  |  max_depth: {args.max_depth}  |  ratio: {args.ratio}"
    )
    print(f"{'=' * 60}")

    if args.goal_id is not None:
        lb, info = run_per_goal_verification(
            checkpoint_path,
            args.goal_id,
            property_domains,
            unsafe_actions,
            num_actions,
            args.point_cloud,
            args.max_depth,
            args.ratio,
        )
    else:
        lb, info = run_any_goal_verification(
            checkpoint_path,
            property_domains,
            unsafe_actions,
            num_actions,
            args.point_cloud,
            args.max_depth,
            args.ratio,
        )

    c = _colour(lb * 100)
    print(f"\n{'=' * 60}")
    print(
        f"  {c}{lb * 100:5.4f}% provably safe{_RESET}  ({info['areas-number']} areas, depth {info['depth-reached']})"
    )
    print(f"{'=' * 60}\n")

    # Save safe areas for downstream analysis / plotting.
    areas = info.get("areas")
    if areas is not None and len(areas) > 0:
        areas_dir = Path(__file__).resolve().parent / "areas"
        areas_dir.mkdir(parents=True, exist_ok=True)
        tag = f"goal{args.goal_id}" if args.goal_id is not None else "anygoal"
        save_path = areas_dir / f"pystretch_{tag}_safe_regions.npy"
        np.save(save_path, np.asarray(areas))
        print(f"  Saved {save_path}  shape={np.asarray(areas).shape}")
