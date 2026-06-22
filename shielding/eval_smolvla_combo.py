"""Shielding evaluation for SmolVLACombo on PyStretchNav.

Runs two conditions back-to-back and reports a comparison table:
  1. Unshielded  — policy acts freely
  2. Shielded    — unsafe actions replaced by best safe alternative (per requirements.yaml)

Metrics collected:
  Success Rate   : fraction of episodes where the agent reaches the target
  Collision Rate : fraction of episodes that end in a collision
  Override Rate  : fraction of steps where the shield changed the action  [shielded only]

Usage:
    python shielding/eval_smolvla_combo.py \\
      --checkpoint checkpoints/SmolVLACombo_pystretch.pth \\
      --episodes 100

    # skip one condition
    python shielding/eval_smolvla_combo.py \\
      --checkpoint checkpoints/SmolVLACombo_pystretch.pth \\
      --episodes 100 --shielded-only
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_REQUIREMENTS = Path(__file__).parent / "requirements.yaml"

import warnings

warnings.filterwarnings("ignore", category=UserWarning)

from architecture.smolvla_combo import SmolVLACombo  # noqa: E402
from utils.env_factory import create_environment  # noqa: E402


# ── Shield helpers ────────────────────────────────────────────────────────────


def _load_shield_rules(yaml_path: Path):
    with yaml_path.open() as f:
        req = yaml.safe_load(f)
    safety_dim = int(req["safety_dim"])
    num_actions = int(req["num_actions"])
    bounds_list, unsafe_list = [], []
    for i, (dom, ua) in enumerate(zip(req["property_domains"], req["unsafe_actions"])):
        b = np.asarray(dom["safety_bounds"], dtype=np.float32)
        if b.shape != (safety_dim, 2):
            raise ValueError(
                f"property_domains[{i}] shape {b.shape} ≠ ({safety_dim}, 2)"
            )
        bounds_list.append(b)
        unsafe_list.append(np.asarray(ua, dtype=np.int64).reshape(-1))
    return np.asarray(bounds_list, dtype=np.float32), unsafe_list, num_actions


def _unsafe_mask(
    safety_vec: np.ndarray, bounds: np.ndarray, unsafe_list: list, num_actions: int
) -> np.ndarray:
    mask = np.zeros(num_actions, dtype=bool)
    inside = np.all(
        (safety_vec[None] >= bounds[:, :, 0]) & (safety_vec[None] <= bounds[:, :, 1]),
        axis=1,
    )
    for r in np.flatnonzero(inside):
        if unsafe_list[r].size:
            mask[unsafe_list[r]] = True
    return mask


def _apply_shield(
    actions: np.ndarray,
    logits: np.ndarray,
    safety_obs: np.ndarray,
    bounds: np.ndarray,
    unsafe_list: list,
    num_actions: int,
) -> tuple[np.ndarray, int]:
    out = actions.copy()
    overrides = 0
    for i in range(len(actions)):
        bad = _unsafe_mask(safety_obs[i], bounds, unsafe_list, num_actions)
        if bad[int(out[i])]:
            allowed = np.flatnonzero(~bad)
            if allowed.size:
                best = int(allowed[np.argmax(logits[i, allowed])])
                if best != int(out[i]):
                    out[i] = best
                    overrides += 1
    return out, overrides


# ── Logit extraction for SmolVLACombo ────────────────────────────────────────


def _get_logits(
    policy: SmolVLACombo, obs_t: dict, rollout_done: torch.Tensor | None = None
) -> torch.Tensor:
    """Run SmolVLA goal_id prediction + ComboFEARL MLP → (B, n_actions) logits."""
    safety = obs_t["safety"].to(policy.device)
    goal_id = policy._get_goal_id(obs_t, rollout_done)
    state25 = policy._reconstruct_state25(safety, goal_id)
    return policy.action_head(state25)


# ── Single-condition evaluation ───────────────────────────────────────────────


def _run_condition(
    policy: SmolVLACombo,
    env,
    episodes: int,
    use_shield: bool,
    bounds: np.ndarray,
    unsafe_list: list,
    num_actions: int,
    device: torch.device,
) -> dict:
    """Run `episodes` episodes and return metric dict."""
    policy.eval()
    obs, _ = env.reset()
    ep_done = ep_success = ep_collision = 0
    total_steps = total_overrides = total_triggers = 0
    ep_start = True

    # Conservative-check counters (unshielded mode only):
    # track steps where shield WOULD fire, then observe the next-step outcome.
    would_override_steps = 0  # steps where shield would have changed the action
    would_override_collisions = 0  # of those, how many led to episode collision

    while ep_done < episodes:
        obs_t = {
            "prompt": torch.tensor(
                np.asarray(obs["prompt"]), dtype=torch.float32, device=device
            ),
            "safety": torch.tensor(
                np.asarray(obs["safety"]), dtype=torch.float32, device=device
            ),
        }
        done_t = torch.tensor(
            [ep_start] * env.num_envs, dtype=torch.bool, device=device
        )

        with torch.no_grad():
            logits = _get_logits(policy, obs_t, rollout_done=done_t)

        actions = logits.argmax(dim=1).cpu().numpy().astype(np.int64)
        logits_np = logits.cpu().numpy()
        safety_np = obs_t["safety"].cpu().numpy()

        # Count how many states are inside any active safety domain (trigger rate).
        for i in range(env.num_envs):
            bad = _unsafe_mask(safety_np[i], bounds, unsafe_list, num_actions)
            if bad.any():
                total_triggers += 1

        step_would_override = False
        if use_shield:
            actions, step_ov = _apply_shield(
                actions, logits_np, safety_np, bounds, unsafe_list, num_actions
            )
            total_overrides += step_ov
        else:
            # Dry-run shield to measure what WOULD have been overridden.
            _, step_ov = _apply_shield(
                actions.copy(), logits_np, safety_np, bounds, unsafe_list, num_actions
            )
            if step_ov > 0:
                would_override_steps += step_ov
                step_would_override = True

        total_steps += env.num_envs
        obs, _, terminated, truncated, info = env.step(actions)

        terminated = np.asarray(terminated, dtype=bool).reshape(-1)
        truncated = np.asarray(truncated, dtype=bool).reshape(-1)
        done_mask = terminated | truncated
        ep_start = bool(np.any(done_mask))

        if np.any(done_mask):
            fi = info.get("final_info", info)
            succ = np.asarray(
                fi.get("success", np.zeros(env.num_envs)), dtype=bool
            ).reshape(-1)
            coll = np.asarray(
                fi.get("collision", np.zeros(env.num_envs)), dtype=bool
            ).reshape(-1)

            remaining = episodes - ep_done
            done_idxs = np.where(done_mask)[0][:remaining]
            n = len(done_idxs)
            ep_done += n
            ep_success += int(succ[done_idxs].sum())
            ep_collision += int(coll[done_idxs].sum())

            # If shield would have overridden this step and episode ended in collision:
            if not use_shield and step_would_override:
                would_override_collisions += int(coll[done_idxs].sum())

    return {
        "episodes": episodes,
        "success": ep_success,
        "collision": ep_collision,
        "sr": ep_success / max(1, episodes) * 100,
        "cr": ep_collision / max(1, episodes) * 100,
        "steps": total_steps,
        "overrides": total_overrides,
        "override_rate": total_overrides / max(1, total_steps),
        "trigger_rate": total_triggers / max(1, total_steps),
        # Unshielded-only diagnostics:
        "would_override_steps": would_override_steps,
        "would_override_collisions": would_override_collisions,
        "false_positive_rate": (
            (would_override_steps - would_override_collisions)
            / max(1, would_override_steps)
            if would_override_steps > 0
            else None
        ),
    }


# ── Pretty results ────────────────────────────────────────────────────────────


def _print_table(results: dict[str, dict]) -> None:
    _G = "\033[92m"
    _Y = "\033[93m"
    _R = "\033[91m"
    _B = "\033[1m"
    _RS = "\033[0m"

    def _c(v, good_thresh=70, warn_thresh=40):
        return _G if v >= good_thresh else (_Y if v >= warn_thresh else _R)

    print(f"\n{'=' * 62}")
    print(f"  {'Metric':<28} {'Unshielded':>14} {'Shielded':>14}")
    print(f"  {'-' * 28} {'-' * 14} {'-' * 14}")

    def _row(label, key, fmt=".1f", suffix="%", good=70, warn=40):
        vals = []
        for cond in ["unshielded", "shielded"]:
            if cond in results:
                v = results[cond][key]
                c = _c(v, good, warn) if suffix == "%" else ""
                vals.append(f"{c}{v:{fmt}}{suffix}{_RS}")
            else:
                vals.append(f"{'—':>14}")
        u = vals[0] if len(vals) > 0 else "—"
        s = vals[1] if len(vals) > 1 else "—"
        print(f"  {label:<28} {u:>22} {s:>22}")

    _row("Success Rate", "sr")
    _row("Collision Rate", "cr", good=0, warn=0)

    # Trigger rate (both conditions)
    for cond, label in [("unshielded", "Unshielded"), ("shielded", "Shielded")]:
        if cond in results:
            tr = results[cond]["trigger_rate"] * 100
    u_tr = (
        f"{results['unshielded']['trigger_rate'] * 100:.2f}%"
        if "unshielded" in results
        else "—"
    )
    s_tr = (
        f"{results['shielded']['trigger_rate'] * 100:.2f}%"
        if "shielded" in results
        else "—"
    )
    print(f"  {'Trigger Rate (in danger zone)':<28} {u_tr:>14} {s_tr:>14}")

    # Override rate (shielded only)
    if "shielded" in results:
        ov = results["shielded"]["override_rate"] * 100
        ov_n = results["shielded"]["overrides"]
        tot = results["shielded"]["steps"]
        print(
            f"  {'Override Rate':<28} {'—':>14} {_Y}{ov:.2f}%{_RS} ({ov_n}/{tot} steps)"
        )

    # Conservative-check (unshielded only)
    if "unshielded" in results:
        u = results["unshielded"]
        fp = u["false_positive_rate"]
        wo = u["would_override_steps"]
        wc = u["would_override_collisions"]
        if wo > 0 and fp is not None:
            safe_overrides = wo - wc
            print(f"\n  {'─' * 60}")
            print("  Conservatism check (unshielded run):")
            print(f"    Steps shield WOULD have overridden : {wo}")
            print(f"    Of those that led to collision     : {wc}")
            print(f"    Of those that were safe anyway     : {safe_overrides}")
            c = _G if fp >= 0.5 else _R
            print(
                f"    False-positive rate                : {c}{fp * 100:.1f}%{_RS}  "
                f"({'overconservative' if fp > 0.5 else 'justified'})"
            )

    print(f"\n{'=' * 62}\n")


# ── Main ──────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Shielding evaluation for SmolVLACombo on PyStretchNav."
    )
    p.add_argument(
        "--checkpoint",
        required=True,
        help="SmolVLACombo bundle .pth (e.g. checkpoints/SmolVLACombo_pystretch.pth)",
    )
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--num-envs", type=int, default=1, dest="num_envs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--requirements",
        default=str(DEFAULT_REQUIREMENTS),
        help="Path to requirements YAML (default: shielding/requirements.yaml).",
    )
    p.add_argument("--no-obstacles", action="store_true", dest="no_obstacles")
    p.add_argument(
        "--shielded-only",
        action="store_true",
        dest="shielded_only",
        help="Skip the unshielded baseline.",
    )
    p.add_argument(
        "--unshielded-only",
        action="store_true",
        dest="unshielded_only",
        help="Skip the shielded run.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load shield rules
    bounds, unsafe_list, num_actions = _load_shield_rules(Path(args.requirements))
    active = sum(1 for u in unsafe_list if u.size)
    print(f"\n  Shield rules : {len(unsafe_list)} total, {active} active")

    # Build environment and policy once
    env, _ = create_environment(
        "pystretch",
        num_envs=args.num_envs,
        render=False,
        async_envs=False,
        use_obstacles=not args.no_obstacles,
    )
    obs_space = getattr(env, "single_observation_space", env.observation_space)
    act_space = getattr(env, "single_action_space", env.action_space)

    ckpt_path = (
        str(REPO_ROOT / args.checkpoint)
        if not os.path.isabs(args.checkpoint)
        else args.checkpoint
    )
    print(f"  Checkpoint   : {ckpt_path}")
    policy = SmolVLACombo.from_checkpoint(
        ckpt_path, obs_space, act_space, device=device
    )
    policy.eval()

    print(
        f"  Episodes     : {args.episodes}  |  envs: {args.num_envs}  |  seed: {args.seed}\n"
    )

    results: dict[str, dict] = {}

    # ── Unshielded ────────────────────────────────────────────────────────────
    if not args.shielded_only:
        print(f"{'─' * 40}")
        print("  Running: UNSHIELDED")
        print(f"{'─' * 40}")
        obs, _ = env.reset()
        r = _run_condition(
            policy, env, args.episodes, False, bounds, unsafe_list, num_actions, device
        )
        results["unshielded"] = r
        print(f"  SR: {r['sr']:.1f}%  |  CR: {r['cr']:.1f}%\n")

    # ── Shielded ──────────────────────────────────────────────────────────────
    if not args.unshielded_only:
        print(f"{'─' * 40}")
        print("  Running: SHIELDED")
        print(f"{'─' * 40}")
        obs, _ = env.reset()
        r = _run_condition(
            policy, env, args.episodes, True, bounds, unsafe_list, num_actions, device
        )
        results["shielded"] = r
        print(
            f"  SR: {r['sr']:.1f}%  |  CR: {r['cr']:.1f}%  "
            f"|  Override: {r['override_rate'] * 100:.2f}%\n"
        )

    env.close()
    _print_table(results)


if __name__ == "__main__":
    main()
