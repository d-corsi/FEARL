"""Automatic data-driven refinement of shielding requirements.

Runs unshielded episodes, records which rule+action combinations occurred
before collisions (true positives) versus in safe trajectories (false
positives), then tightens each rule's bounds to the minimum threshold that
still covers every collision-preceding trigger.

Algorithm
---------
For each active rule r with constrained dimension(s) d:
  1. Collect all steps where rule r fires AND the policy chose the unsafe action.
  2. Label each step as DANGEROUS (collision occurs within `lookahead` steps)
     or SAFE (no collision nearby).
  3. New threshold for d:
       upper bound → max(d_value in DANGEROUS steps) × margin   [capped at original]
       lower bound → min(d_value in DANGEROUS steps) / margin   [capped at original]
  4. If no DANGEROUS steps for rule r → rule never protected a real collision;
     halve the original threshold (aggressively tighten).

Saves refined requirements to --output (default: shielding/requirements_refined.yaml).

Usage:
    python shielding/refine_requirements.py \\
      --checkpoint checkpoints/SmolVLACombo_pystretch.pth \\
      --episodes 300 \\
      --lookahead 15 \\
      --output shielding/requirements_refined.yaml
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from architecture.smolvla_combo import SmolVLACombo
from utils.env_factory import create_environment

DEFAULT_REQ  = Path(__file__).parent / "requirements.yaml"
DEFAULT_OUT  = Path(__file__).parent / "requirements_refined.yaml"

_G  = "\033[92m"; _Y = "\033[93m"; _R = "\033[91m"
_B  = "\033[1m";  _RS = "\033[0m"


# ── YAML / rule helpers ───────────────────────────────────────────────────────

def load_requirements(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def parse_rules(req: dict):
    """Return (bounds_list, unsafe_list, safety_dim, num_actions).

    bounds_list[r] : np.ndarray (safety_dim, 2)
    unsafe_list[r] : np.ndarray of forbidden action indices (empty = inactive)
    """
    safety_dim  = int(req["safety_dim"])
    num_actions = int(req["num_actions"])
    bounds_list, unsafe_list = [], []
    for dom, ua in zip(req["property_domains"], req["unsafe_actions"]):
        b = np.asarray(dom["safety_bounds"], dtype=np.float64)
        bounds_list.append(b)
        unsafe_list.append(np.asarray(ua, dtype=np.int64).reshape(-1))
    return bounds_list, unsafe_list, safety_dim, num_actions


def dim_max(dim: int, safety_dim: int) -> float:
    """Full range upper bound: 1.0 for pose/target dims, 3.0 for lidar."""
    return 3.0 if dim >= 9 else 1.0


def binding_dims(bounds: np.ndarray, safety_dim: int) -> list[tuple[int, str, float]]:
    """Return list of (dim_idx, 'upper'|'lower', current_bound) for constrained dims."""
    result = []
    for d in range(safety_dim):
        lo, hi = bounds[d]
        dmax = dim_max(d, safety_dim)
        if hi < dmax - 1e-6:           # upper bound is constraining
            result.append((d, "upper", hi))
        if lo > 1e-6:                  # lower bound is constraining
            result.append((d, "lower", lo))
    return result


# ── Logit + shield helpers ────────────────────────────────────────────────────

def get_logits(policy: SmolVLACombo, obs_t: dict, rollout_done) -> torch.Tensor:
    safety  = obs_t["safety"].to(policy.device)
    goal_id = policy._get_goal_id(obs_t, rollout_done)
    state25 = policy._reconstruct_state25(safety, goal_id)
    return policy.action_head(state25)


def rule_fires(safety: np.ndarray, bounds: np.ndarray) -> bool:
    return bool(np.all((safety >= bounds[:, 0]) & (safety <= bounds[:, 1])))


# ── Data collection ───────────────────────────────────────────────────────────

def collect_episodes(
    policy: SmolVLACombo,
    env,
    n_episodes: int,
    bounds_list: list,
    unsafe_list: list,
    device: torch.device,
    lookahead: int,
) -> list[dict]:
    """Run n_episodes unshielded. Return list of per-episode dicts.

    Each episode dict:
        steps : list of {safety, action, rule_triggers}
        collision : bool
    """
    policy.eval()
    episodes = []
    obs, _ = env.reset()
    ep_steps  = []
    ep_start  = True
    ep_done   = 0

    print(f"  Collecting {n_episodes} unshielded episodes …")

    while ep_done < n_episodes:
        obs_t = {
            "prompt": torch.tensor(np.asarray(obs["prompt"]), dtype=torch.float32, device=device),
            "safety": torch.tensor(np.asarray(obs["safety"]), dtype=torch.float32, device=device),
        }
        done_t = torch.tensor([ep_start], dtype=torch.bool, device=device)

        with torch.no_grad():
            logits = get_logits(policy, obs_t, done_t)

        action    = int(logits.argmax(1).item())
        safety_np = obs_t["safety"].cpu().numpy()[0]

        # Record which rules fire for this (state, action) pair
        rule_triggers = [
            bool(ua.size > 0 and action in ua and rule_fires(safety_np, b))
            for b, ua in zip(bounds_list, unsafe_list)
        ]
        ep_steps.append({"safety": safety_np.copy(), "action": action,
                         "rule_triggers": rule_triggers})

        obs, _, terminated, truncated, info = env.step(np.array([action]))
        done = bool(np.asarray(terminated)[0] or np.asarray(truncated)[0])
        ep_start = done

        if done:
            fi   = info.get("final_info", info)
            coll = bool(np.asarray(fi.get("collision", [False]))[0])
            episodes.append({"steps": ep_steps, "collision": coll})
            ep_steps = []
            ep_done += 1
            if ep_done % 50 == 0:
                n_coll = sum(1 for e in episodes if e["collision"])
                print(f"    ep {ep_done}/{n_episodes}  collisions so far: {n_coll}")

    n_coll = sum(1 for e in episodes if e["collision"])
    print(f"  Done. Collisions: {n_coll}/{n_episodes}  "
          f"({n_coll/n_episodes*100:.1f}%)\n")
    return episodes


# ── Per-rule analysis ─────────────────────────────────────────────────────────

def analyse_rule(r: int, episodes: list[dict], bounds: np.ndarray,
                 safety_dim: int, lookahead: int) -> dict:
    """For rule r, collect dangerous and safe trigger observations."""
    dangerous: list[np.ndarray] = []
    safe:      list[np.ndarray] = []

    for ep in episodes:
        steps  = ep["steps"]
        n      = len(steps)
        coll   = ep["collision"]
        for i, step in enumerate(steps):
            if not step["rule_triggers"][r]:
                continue
            # Dangerous = collision occurs within `lookahead` steps
            steps_to_end = n - i
            is_dangerous = coll and steps_to_end <= lookahead
            if is_dangerous:
                dangerous.append(step["safety"])
            else:
                safe.append(step["safety"])

    return {
        "dangerous": dangerous,
        "safe":      safe,
        "n_triggers": len(dangerous) + len(safe),
        "n_dangerous": len(dangerous),
        "n_safe": len(safe),
    }


# ── Threshold refinement ──────────────────────────────────────────────────────

def refine_rule_bounds(
    bounds: np.ndarray,
    analysis: dict,
    safety_dim: int,
    margin: float,
    no_danger_factor: float,
) -> np.ndarray:
    """Return tightened bounds for one rule."""
    new_bounds = bounds.copy()
    dangerous  = analysis["dangerous"]
    bdims      = binding_dims(bounds, safety_dim)

    if not bdims:
        return new_bounds

    for d, side, orig in bdims:
        dmax = dim_max(d, safety_dim)

        if dangerous:
            d_vals = np.array([s[d] for s in dangerous])
            if side == "upper":
                # Need to cover max dangerous value; tighten by setting hi = that × margin
                new_hi = float(np.max(d_vals)) * margin
                new_hi = min(new_hi, orig)        # never looser than original
                new_hi = max(new_hi, 0.01)        # physical minimum
                new_bounds[d, 1] = round(new_hi, 4)
            else:  # lower
                new_lo = float(np.min(d_vals)) / margin
                new_lo = max(new_lo, orig)        # never looser than original
                new_lo = min(new_lo, dmax - 0.01)
                new_bounds[d, 0] = round(new_lo, 4)
        else:
            # Rule never protected a real collision → aggressively tighten
            if side == "upper":
                new_bounds[d, 1] = round(orig * no_danger_factor, 4)
            else:
                new_bounds[d, 0] = round(min(orig / no_danger_factor, dmax - 0.01), 4)

    return new_bounds


# ── YAML output ───────────────────────────────────────────────────────────────

def build_refined_yaml(req: dict, new_bounds_list: list[np.ndarray]) -> dict:
    """Return a new requirements dict with updated safety_bounds."""
    out = copy.deepcopy(req)
    for r, (dom, new_b) in enumerate(zip(out["property_domains"], new_bounds_list)):
        dom["safety_bounds"] = [[round(float(lo), 4), round(float(hi), 4)]
                                 for lo, hi in new_b]
    return out


def save_yaml(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    print(f"  Saved → {path}")


# ── Summary table ─────────────────────────────────────────────────────────────

def print_summary(bounds_list, new_bounds_list, unsafe_list, analyses, safety_dim):
    print(f"\n{'='*72}")
    print(f"  {'Rule':>4}  {'Dim':>4}  {'Side':>5}  "
          f"{'Old':>8}  {'New':>8}  {'Δ':>8}  {'Triggers':>9}  {'Dangerous':>10}")
    print(f"  {'-'*68}")

    for r, (old_b, new_b, ua, ana) in enumerate(
        zip(bounds_list, new_bounds_list, unsafe_list, analyses)
    ):
        if ua.size == 0:
            continue
        bdims = binding_dims(old_b, safety_dim)
        if not bdims:
            continue
        for d, side, orig in bdims:
            new_val = new_b[d, 1] if side == "upper" else new_b[d, 0]
            delta   = new_val - orig
            col     = _G if delta < -1e-6 else (_Y if abs(delta) < 1e-6 else _R)
            n_trig  = ana["n_triggers"]
            n_dang  = ana["n_dangerous"]
            fp_pct  = (1 - n_dang / max(1, n_trig)) * 100
            print(
                f"  {r:>4}  {d:>4}  {side:>5}  "
                f"{orig:>8.4f}  {new_val:>8.4f}  "
                f"{col}{delta:>+8.4f}{_RS}  "
                f"{n_trig:>9}  {n_dang:>8} ({fp_pct:4.0f}% FP)"
            )
    print(f"{'='*72}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Data-driven refinement of shielding requirements."
    )
    p.add_argument("--checkpoint", required=True,
                   help="SmolVLACombo bundle .pth")
    p.add_argument("--requirements", default=str(DEFAULT_REQ),
                   help=f"Input requirements YAML (default: {DEFAULT_REQ})")
    p.add_argument("--output",       default=str(DEFAULT_OUT),
                   help=f"Output refined YAML (default: {DEFAULT_OUT})")
    p.add_argument("--episodes",     type=int,   default=300,
                   help="Unshielded episodes to collect (default: 300)")
    p.add_argument("--lookahead",    type=int,   default=15,
                   help="Steps before episode end to label as dangerous (default: 15)")
    p.add_argument("--margin",       type=float, default=1.05,
                   help="Safety margin multiplier on max-dangerous value (default: 1.05)")
    p.add_argument("--no-danger-factor", type=float, default=0.5, dest="no_danger_factor",
                   help="Threshold multiplier when rule never caused collision (default: 0.5)")
    p.add_argument("--no-obstacles", action="store_true", dest="no_obstacles")
    p.add_argument("--seed",         type=int,   default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    req_path = Path(args.requirements)
    out_path = Path(args.output)
    ckpt_path = str(REPO_ROOT / args.checkpoint) if not os.path.isabs(args.checkpoint) else args.checkpoint

    print(f"\n{'='*60}")
    print("  Shielding Requirement Refinement")
    print(f"  requirements : {req_path}")
    print(f"  checkpoint   : {ckpt_path}")
    print(f"  episodes     : {args.episodes}  lookahead: {args.lookahead}")
    print(f"  margin       : {args.margin}  no-danger-factor: {args.no_danger_factor}")
    print(f"{'='*60}\n")

    # Load
    req = load_requirements(req_path)
    bounds_list, unsafe_list, safety_dim, num_actions = parse_rules(req)

    env, _ = create_environment(
        "pystretch", num_envs=1, render=False,
        async_envs=False, use_obstacles=not args.no_obstacles,
    )
    obs_space = getattr(env, "single_observation_space", env.observation_space)
    act_space = getattr(env, "single_action_space",    env.action_space)

    policy = SmolVLACombo.from_checkpoint(ckpt_path, obs_space, act_space, device=device)
    policy.eval()

    # Collect data
    episodes = collect_episodes(
        policy, env, args.episodes, bounds_list, unsafe_list, device, args.lookahead
    )
    env.close()

    # Analyse each rule
    analyses = [
        analyse_rule(r, episodes, bounds_list[r], safety_dim, args.lookahead)
        for r in range(len(bounds_list))
    ]

    # Refine bounds
    new_bounds_list = []
    for r, (bounds, ua, ana) in enumerate(zip(bounds_list, unsafe_list, analyses)):
        if ua.size == 0 or ana["n_triggers"] == 0:
            new_bounds_list.append(bounds.copy())  # inactive or never triggered
        else:
            new_bounds_list.append(
                refine_rule_bounds(bounds, ana, safety_dim, args.margin, args.no_danger_factor)
            )

    # Report
    print_summary(bounds_list, new_bounds_list, unsafe_list, analyses, safety_dim)

    # Save
    refined = build_refined_yaml(req, new_bounds_list)
    save_yaml(refined, out_path)

    # Quick expected override reduction estimate
    n_active = sum(1 for ua in unsafe_list if ua.size > 0)
    old_fp = sum(a["n_safe"]      for a in analyses if a["n_triggers"] > 0)
    new_fp_est = sum(
        sum(1 for s in a["safe"]
            if all(new_bounds_list[r][d, 0] <= s[d] <= new_bounds_list[r][d, 1]
                   for d in range(safety_dim)))
        for r, a in enumerate(analyses) if unsafe_list[r].size > 0 and a["n_triggers"] > 0
    )
    print(f"  Active rules          : {n_active}")
    print(f"  Old false-pos triggers: {old_fp}")
    print(f"  Est. new false-pos    : {new_fp_est}  "
          f"(~{(1 - new_fp_est/max(1,old_fp))*100:.0f}% reduction)")
    print(f"\n  Run eval with refined requirements:\n"
          f"    python shielding/eval_smolvla_combo.py \\\n"
          f"      --checkpoint {args.checkpoint} \\\n"
          f"      --requirements {out_path} \\\n"
          f"      --episodes 100\n")


if __name__ == "__main__":
    main()
