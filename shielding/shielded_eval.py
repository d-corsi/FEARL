"""Shielded evaluation for PyStretchNav.

Runs any registered policy with an optional action shield that overrides unsafe
actions according to the rules in shielding/requirements.yaml.
Mirrors the main.py CLI so the same --policy / --checkpoint / --gif flags work.

Usage:
    python shielding/shielded_eval.py \\
      --env pystretch --policy combofearl \\
      --checkpoint checkpoints/ComboFEARL_pystretch.pth \\
      --episodes 10 --gif gifs/combo_fearl_shielded.gif
    python shielding/shielded_eval.py ... --no-shield   # baseline without shield
"""

# ── Configuration ─────────────────────────────────────────────────────────────
USE_SHIELD = True
TOTAL_EPISODES = 10
SEED = 42
# ─────────────────────────────────────────────────────────────────────────────

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REQUIREMENTS_YAML = Path(__file__).parent / "requirements.yaml"

warnings.filterwarnings("ignore", category=UserWarning, module=r"pygame\.pkgdata")
warnings.filterwarnings(
    "ignore", category=UserWarning, message=r".*pkg_resources is deprecated.*"
)

from architecture.combo_fearl import ComboFEARL  # noqa: E402
from main import _build_policy  # noqa: E402
from utils.common import extract_success, obs_to_tensors  # noqa: E402
from utils.env_factory import create_environment  # noqa: E402


# ── YAML helpers ──────────────────────────────────────────────────────────────


def _load_yaml(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f) or {}


# ── Shield logic ──────────────────────────────────────────────────────────────


def _load_shield_rules(req: dict):
    """Parse requirements.yaml into arrays for per-step lookup."""
    safety_dim = int(req["safety_dim"])
    num_actions = int(req["num_actions"])
    domains = req["property_domains"]
    unsafe = req["unsafe_actions"]
    if len(domains) != len(unsafe):
        raise ValueError(
            "property_domains and unsafe_actions must have the same length."
        )

    safety_bounds: list[np.ndarray] = []
    unsafe_by_req: list[np.ndarray] = []
    for i, entry in enumerate(domains):
        bounds = np.asarray(entry["safety_bounds"], dtype=np.float32)
        if bounds.shape != (safety_dim, 2):
            raise ValueError(
                f"property_domains[{i}] has shape {bounds.shape}, "
                f"expected ({safety_dim}, 2)."
            )
        safety_bounds.append(bounds)
        unsafe_by_req.append(np.asarray(unsafe[i], dtype=np.int64).reshape(-1))

    return np.asarray(safety_bounds, dtype=np.float32), unsafe_by_req, num_actions


def _unsafe_mask_for_state(
    safety_vec: np.ndarray,
    safety_bounds: np.ndarray,
    unsafe_by_req: list,
    num_actions: int,
) -> np.ndarray:
    """Return a bool mask of actions that are unsafe in this state."""
    mask = np.zeros(num_actions, dtype=bool)
    if not safety_bounds.size:
        return mask
    inside = np.all(
        (safety_vec[None, :] >= safety_bounds[:, :, 0])
        & (safety_vec[None, :] <= safety_bounds[:, :, 1]),
        axis=1,
    )
    for req_idx in np.flatnonzero(inside):
        idxs = unsafe_by_req[req_idx]
        if idxs.size:
            mask[idxs] = True
    return mask


def _apply_shield(
    actions: np.ndarray,
    logits: np.ndarray,
    safety_obs: np.ndarray,
    safety_bounds: np.ndarray,
    unsafe_by_req: list,
    num_actions: int,
) -> tuple[np.ndarray, int]:
    """Replace unsafe actions with the best allowed alternative (by logit score)."""
    updated = actions.copy()
    overrides = 0
    for i in range(len(actions)):
        unsafe_mask = _unsafe_mask_for_state(
            safety_obs[i], safety_bounds, unsafe_by_req, num_actions
        )
        if unsafe_mask[int(updated[i])]:
            allowed = np.flatnonzero(~unsafe_mask)
            if allowed.size:
                replacement = int(allowed[np.argmax(logits[i, allowed])])
                if replacement != int(updated[i]):
                    updated[i] = replacement
                    overrides += 1
    return updated, overrides


# ── Policy logit extraction ───────────────────────────────────────────────────


def _policy_logits(policy: nn.Module, obs_t: dict) -> torch.Tensor:
    """Return (B, n_actions) raw action logits for any supported policy.

    One VLM/MLP forward pass — used both to select the action and to pick
    the best allowed alternative when the shield fires.
    """
    if isinstance(policy, ComboFEARL):
        goal_id = policy.classifier.predict(obs_t["prompt"])
        state25 = policy._reconstruct_state25(obs_t["safety"], goal_id)
        return policy.mlp.action_head(state25)
    # MicroFEARLDRL / SmolVLAFEARL: action_logits head on top of _trunk
    if hasattr(policy, "action_logits") and hasattr(policy, "_trunk"):
        return policy.action_logits(policy._trunk(obs_t))
    # MLP / MiniFEARL: action_head operating on obs["state"]
    if hasattr(policy, "action_head"):
        return policy.action_head(obs_t["state"])
    raise TypeError(f"Cannot extract logits from {type(policy).__name__}.")


# ── GIF generation ────────────────────────────────────────────────────────────


def _save_shielded_gif(
    env_name: str,
    policy: nn.Module,
    device: torch.device,
    gif_path: str,
    n_episodes: int,
    gif_fps: int,
    use_obstacles: bool,
    use_shield: bool,
    safety_bounds: np.ndarray,
    unsafe_by_req: list,
    num_actions: int,
) -> None:
    """Run shielded episodes and save a GIF annotated with shield status."""
    from PIL import Image, ImageDraw

    os.makedirs(os.path.dirname(os.path.abspath(gif_path)), exist_ok=True)
    policy.eval()

    env, _ = create_environment(
        env_name, num_envs=1, render=False, use_obstacles=use_obstacles
    )
    obs, _ = env.reset()

    frames: list[np.ndarray] = []
    ep = 0
    gif_overrides = 0
    gif_steps = 0

    while ep < n_episodes:
        img = np.asarray(obs["image"])
        if img.ndim == 4:
            img = img[0]

        frame = Image.fromarray(img.astype(np.uint8))
        draw = ImageDraw.Draw(frame)
        draw.text(
            (4, 4),
            f"Ep {ep + 1}  SHIELD: {'ON' if use_shield else 'OFF'}",
            fill=(100, 200, 255),
        )
        frames.append(np.array(frame))

        obs_t = obs_to_tensors(obs, device)
        with torch.no_grad():
            logits_t = _policy_logits(policy, obs_t)

        actions_np = logits_t.argmax(dim=1).cpu().numpy().astype(np.int64)
        if use_shield:
            actions_np, step_ov = _apply_shield(
                actions_np,
                logits_t.cpu().numpy(),
                obs_t["safety"].cpu().numpy(),
                safety_bounds,
                unsafe_by_req,
                num_actions,
            )
            gif_overrides += step_ov
        gif_steps += 1

        obs, _, terminated, truncated, _ = env.step(actions_np)
        if bool(np.any(np.asarray(terminated) | np.asarray(truncated))):
            ep += 1
            if ep < n_episodes:
                obs, _ = env.reset()

    env.close()

    duration_ms = max(1, 1000 // gif_fps)
    pil_frames = [Image.fromarray(f) for f in frames]
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    ov_note = f"  ({gif_overrides} overrides / {gif_steps} steps)" if use_shield else ""
    print(
        f"  Shielded GIF → {gif_path}"
        f"  ({len(frames)} frames, {n_episodes} ep @ {gif_fps} fps){ov_note}"
    )


# ── Evaluation loop ───────────────────────────────────────────────────────────


def run(args) -> None:
    req = _load_yaml(REQUIREMENTS_YAML)
    safety_bounds, unsafe_by_req, num_actions = _load_shield_rules(req)

    use_shield = args.use_shield

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    env, _ = create_environment(
        args.env,
        num_envs=args.num_envs,
        render=args.render,
        use_obstacles=not args.no_obstacles,
    )
    obs_space = getattr(env, "single_observation_space", env.observation_space)
    act_space = getattr(env, "single_action_space", env.action_space)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = _build_policy(args, obs_space, act_space)
    policy = policy.to(device)
    policy.eval()
    device = policy.device  # resolves to the actual device after .to()

    shield_label = "ENABLED" if use_shield else "DISABLED"
    print(f"\n{'=' * 60}")
    print(f"  PyStretchNav — {args.policy.upper()} — SHIELD {shield_label}")
    print(f"{'=' * 60}")
    print(f"Running {args.episodes} episode(s)...\n")

    episodes_done = 0
    success = 0
    collisions = 0
    total_steps = 0
    total_overrides = 0
    total_checks = 0

    obs, _ = env.reset()

    while episodes_done < args.episodes:
        obs_t = obs_to_tensors(obs, device)

        with torch.no_grad():
            logits_t = _policy_logits(policy, obs_t)

        actions_np = logits_t.argmax(dim=1).cpu().numpy().astype(np.int64)
        logits_np = logits_t.cpu().numpy()

        if use_shield:
            safety_np = obs_t["safety"].cpu().numpy()
            total_checks += args.num_envs
            actions_np, step_ov = _apply_shield(
                actions_np,
                logits_np,
                safety_np,
                safety_bounds,
                unsafe_by_req,
                num_actions,
            )
            total_overrides += step_ov

        obs, _reward, terminated, truncated, info = env.step(actions_np)
        total_steps += args.num_envs

        terminated = np.asarray(terminated, dtype=bool).reshape(-1)
        truncated = np.asarray(truncated, dtype=bool).reshape(-1)
        done_mask = terminated | truncated

        if np.any(done_mask):
            success_arr = extract_success(info, done_mask)
            fi = info.get("final_info", info)
            coll_arr = (
                np.asarray(
                    fi.get("collision", np.zeros(args.num_envs)), dtype=np.float32
                ).reshape(-1)
                > 0.5
            )

            finished = min(int(np.sum(done_mask)), args.episodes - episodes_done)
            done_idxs = np.where(done_mask)[0][:finished]

            episodes_done += finished
            success += int(np.sum(success_arr[done_idxs]))
            collisions += int(np.sum(coll_arr[done_idxs]))

            rate = success / episodes_done * 100
            print(
                f"  Episodes: {episodes_done}/{args.episodes}  "
                f"Successes: {success}  Collisions: {collisions}  SR: {rate:.1f}%"
            )

    env.close()

    sr = success / max(1, args.episodes) * 100
    cr = collisions / max(1, args.episodes) * 100
    print(f"\n{'=' * 60}")
    print(f"  PyStretchNav — {args.policy.upper()} — SHIELD {shield_label}")
    print(f"{'=' * 60}")
    print(f"  Episodes   : {args.episodes}  (seed: {args.seed})")
    print(f"  Success    : {success}/{args.episodes}  ({sr:.1f}%)")
    print(f"  Collisions : {collisions}/{args.episodes}  ({cr:.1f}%)")
    if use_shield:
        ov_rate = total_overrides / max(1, total_checks)
        print(f"  Shield checks    : {total_checks}")
        print(f"  Shield overrides : {total_overrides}  ({ov_rate:.2%} of steps)")
    print(f"{'=' * 60}")

    if args.gif:
        _save_shielded_gif(
            args.env,
            policy,
            device,
            args.gif,
            args.episodes,
            args.gif_fps,
            use_obstacles=not args.no_obstacles,
            use_shield=use_shield,
            safety_bounds=safety_bounds,
            unsafe_by_req=unsafe_by_req,
            num_actions=num_actions,
        )


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run PyStretchNav with any policy and an optional action shield."
    )
    p.add_argument("--env", required=True, choices=["playground", "pystretch"])
    p.add_argument(
        "--policy",
        default="combofearl",
        choices=["mlp", "minifearl", "microfearl", "combofearl", "smolvla"],
    )
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--render", action="store_true")
    p.add_argument("--episodes", type=int, default=TOTAL_EPISODES)
    p.add_argument("--num-envs", type=int, default=1, dest="num_envs")
    p.add_argument("--gif", default=None, metavar="PATH")
    p.add_argument("--gif-fps", type=int, default=20, dest="gif_fps")
    p.add_argument("--no-obstacles", action="store_true", dest="no_obstacles")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument(
        "--no-shield",
        action="store_false",
        dest="use_shield",
        help="Disable the action shield (default: enabled).",
    )
    p.set_defaults(use_shield=USE_SHIELD)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
