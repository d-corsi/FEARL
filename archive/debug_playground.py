"""Visualise MiniFEARL's action distribution at every step.

For each timestep prints a colour-coded probability bar for every action,
plus entropy (bits) and perplexity.  An episode summary box reports averages,
extremes, and action-frequency counts.

Usage
─────
  # pretrained checkpoint (default: checkpoints/MiniFEARL_playground_quick.pth)
  python debug.py

  # explicit checkpoint
  python debug.py --checkpoint checkpoints/MiniFEARL_playground_run0.pth

  # random weights (sanity check — distribution should be ~uniform)
  python debug.py --random

  # fewer episodes, print every 5 steps, stochastic policy
  python debug.py --episodes 2 --every 5 --stochastic
"""

from __future__ import annotations

import argparse
import math
import os
import warnings

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=UserWarning, module=r"pygame\.pkgdata")
warnings.filterwarnings(
    "ignore", category=UserWarning, message=r".*pkg_resources is deprecated.*"
)
warnings.filterwarnings("ignore", category=UserWarning, message=r".*torch<2\.8\.0.*")

from architecture.minifearl_policy import MiniFEARL  # noqa: E402
from architecture.mlp_policy import MLP  # noqa: E402
from utils.env_factory import create_environment  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────────────────────────────────────

ACTION_NAMES = ["right", "left", "down", "up"]
DEFAULT_CKPT = "checkpoints/MiniFEARL_playground_quick.pth"
DEFAULT_MLP_CKPT = "checkpoints/MLP_playground_s099.pth"
BAR_W = 8  # visible chars in each probability bar
BOX_W = 58  # inner width of summary boxes

# ─────────────────────────────────────────────────────────────────────────────
#  ANSI colours
# ─────────────────────────────────────────────────────────────────────────────


class C:
    RST = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BRED = "\033[91m"
    BGREEN = "\033[92m"
    BYELLOW = "\033[93m"
    BBLUE = "\033[94m"
    BMAGENTA = "\033[95m"
    BCYAN = "\033[96m"
    BWHITE = "\033[97m"


# ─────────────────────────────────────────────────────────────────────────────
#  Visual helpers
# ─────────────────────────────────────────────────────────────────────────────


def _bar(p: float, width: int = BAR_W) -> str:
    filled = round(p * width)
    return "█" * filled + "░" * (width - filled)


def _prob_color(p: float) -> str:
    if p >= 0.50:
        return C.BGREEN
    if p >= 0.25:
        return C.BYELLOW
    if p >= 0.10:
        return C.YELLOW
    return C.DIM


def _entropy_color(h: float, h_max: float) -> str:
    r = h / max(h_max, 1e-9)
    if r < 0.30:
        return C.BGREEN  # confident
    if r < 0.60:
        return C.BYELLOW
    return C.BRED  # uncertain / near-uniform


def _decode_prompt(obs: dict) -> str:
    arr = np.asarray(obs["prompt"])
    if arr.ndim == 2:
        arr = arr[0]
    return bytes(arr.astype(np.uint8)).rstrip(b"\x00").decode("utf-8", errors="replace")


def _obs_to_tensors(obs: dict, device: torch.device) -> dict:
    return {
        k: torch.as_tensor(v, dtype=torch.float32).to(device)
        for k, v in obs.items()
        if isinstance(v, np.ndarray)
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Inference — student distribution + teacher oracle action
# ─────────────────────────────────────────────────────────────────────────────


def get_teacher_action(teacher: MLP, obs_t: dict) -> int:
    """Deterministic argmax from the MLP teacher (uses privileged state)."""
    with torch.no_grad():
        return int(teacher.forward(obs_t, deterministic=True)[0].item())


def step_policy(
    policy: MiniFEARL,
    obs_t: dict,
    deterministic: bool,
) -> tuple[int, np.ndarray]:
    """Return (chosen_action, prob_array)."""
    with torch.no_grad():
        context, safety = policy.encode_context(obs_t)
        logits = policy.action_head(torch.cat([context, safety], dim=1))
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        if deterministic:
            action = int(torch.argmax(logits, dim=1).item())
        else:
            action = int(torch.distributions.Categorical(logits=logits).sample().item())
    return action, probs


# ─────────────────────────────────────────────────────────────────────────────
#  Per-step print
# ─────────────────────────────────────────────────────────────────────────────


def print_step_line(
    step: int,
    probs: np.ndarray,
    action: int,
    labels: list[str],
    h_bits: float,
    perp: float,
    h_max: float,
    teacher_action: int | None = None,
) -> None:
    # Distribution blocks — ★ = student choice, T = teacher choice
    blocks = []
    for i, (name, p) in enumerate(zip(labels, probs)):
        col = _prob_color(p)
        bar = _bar(p)
        if i == action and i == teacher_action:
            mark = f"{C.BGREEN}★{C.RST}"  # both agree
        elif i == action:
            mark = f"{C.BGREEN}★{C.RST}"  # student only
        elif i == teacher_action:
            mark = f"{C.BYELLOW}T{C.RST}"  # teacher only
        else:
            mark = " "
        blocks.append(
            f"{mark}{C.BOLD}{col}{name:<5}{C.RST}"
            f"[{col}{bar}{C.RST}{col}{p * 100:5.1f}%{C.RST}]"
        )
    dist_str = "  ".join(blocks)

    hc = _entropy_color(h_bits, h_max)
    h_str = f"H={hc}{C.BOLD}{h_bits:.3f}{C.RST}"
    p_str = f"Perp={hc}{C.BOLD}{perp:5.2f}{C.RST}"

    if teacher_action is not None:
        match = action == teacher_action
        t_name = labels[teacher_action]
        t_mark = f"{C.BGREEN}✓{C.RST}" if match else f"{C.BRED}✗{C.RST}"
        t_col = C.BGREEN if match else C.BRED
        t_str = f"│ T:{t_col}{C.BOLD}{t_name:<5}{C.RST}{t_mark}"
    else:
        t_str = ""

    print(f"  {C.DIM}{step:>4}{C.RST} │ {dist_str} │ {h_str}  {p_str}  {t_str}")


# ─────────────────────────────────────────────────────────────────────────────
#  Episode summary box
# ─────────────────────────────────────────────────────────────────────────────


def print_episode_summary(
    ep_idx: int,
    n_episodes: int,
    success: bool,
    n_steps: int,
    prompt: str,
    entropies: list[float],
    perplexities: list[float],
    action_counts: list[int],
    labels: list[str],
    h_max: float,
    agreement_steps: int | None = None,
) -> None:
    avg_h = float(np.mean(entropies))
    avg_p = float(np.mean(perplexities))
    min_h = float(np.min(entropies))
    max_h = float(np.max(entropies))
    min_s = int(np.argmin(entropies)) + 1
    max_s = int(np.argmax(entropies)) + 1
    dom = int(np.argmax(action_counts))
    dom_pct = action_counts[dom] / max(n_steps, 1) * 100

    hc = _entropy_color(avg_h, h_max)
    hcl = _entropy_color(min_h, h_max)
    hch = _entropy_color(max_h, h_max)
    rc = (
        f"{C.BGREEN}{C.BOLD}SUCCESS ✓{C.RST}"
        if success
        else f"{C.BRED}{C.BOLD}FAILURE ✗{C.RST}"
    )
    inner = BOX_W

    def _box_row(label: str, value: str) -> None:
        lw = 20
        print(f"  {C.BCYAN}║{C.RST}  {C.BOLD}{label:<{lw}}{C.RST}{value}")

    top_title = f" Episode {ep_idx}/{n_episodes} — {n_steps} steps "

    print(f"\n  {C.BCYAN}╔{'═' * inner}╗{C.RST}")
    print(f"  {C.BCYAN}║{C.BOLD}{top_title.center(inner)}{C.RST}{C.BCYAN}║{C.RST}")
    print(f"  {C.BCYAN}╠{'─' * inner}╣{C.RST}")
    _box_row("result", rc)
    _box_row("prompt", f'{C.DIM}"{prompt[:36]}"{C.RST}')
    print(f"  {C.BCYAN}╠{'─' * inner}╣{C.RST}")
    _box_row("avg entropy", f"{hc}{C.BOLD}{avg_h:.4f}{C.RST} bits")
    _box_row("avg perplexity", f"{hc}{C.BOLD}{avg_p:.3f}{C.RST}")
    _box_row(
        "min entropy",
        f"{hcl}{C.BOLD}{min_h:.4f}{C.RST} bits   (step {min_s}, most confident)",
    )
    _box_row(
        "max entropy",
        f"{hch}{C.BOLD}{max_h:.4f}{C.RST} bits   (step {max_s}, most uncertain)",
    )
    print(f"  {C.BCYAN}╠{'─' * inner}╣{C.RST}")
    if agreement_steps is not None:
        agr_pct = agreement_steps / max(n_steps, 1) * 100
        agr_col = (
            C.BGREEN if agr_pct >= 70 else (C.BYELLOW if agr_pct >= 40 else C.BRED)
        )
        _box_row(
            "teacher agree",
            f"{agr_col}{C.BOLD}{agreement_steps}/{n_steps}  ({agr_pct:.1f}%){C.RST}"
            f"  {C.DIM}★ matches T{C.RST}",
        )
    _box_row(
        "dominant action",
        f"{C.BYELLOW}{C.BOLD}{labels[dom]}{C.RST}  ({dom_pct:.1f}% of steps)",
    )
    freq_parts = []
    for name, cnt in zip(labels, action_counts):
        pct = cnt / max(n_steps, 1) * 100
        freq_parts.append(f"{C.BOLD}{name}{C.RST}:{C.BWHITE}{cnt}{C.RST}({pct:.0f}%)")
    _box_row("action counts", "  ".join(freq_parts))
    print(f"  {C.BCYAN}╚{'═' * inner}╝{C.RST}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  Overall summary
# ─────────────────────────────────────────────────────────────────────────────


def print_overall_summary(
    n_episodes: int,
    n_successes: int,
    all_entropies: list[float],
    all_perplexities: list[float],
    total_agreement: int | None = None,
    total_steps: int | None = None,
) -> None:
    inner = BOX_W
    avg_h = float(np.mean(all_entropies))
    avg_p = float(np.mean(all_perplexities))
    rate = n_successes / max(n_episodes, 1) * 100
    rc = C.BGREEN if rate >= 50 else (C.BYELLOW if rate >= 20 else C.BRED)

    def _row(label: str, value: str) -> None:
        print(f"  {C.BWHITE}║{C.RST}  {C.BOLD}{label:<20}{C.RST}{value}")

    print(f"  {C.BWHITE}╔{'═' * inner}╗{C.RST}")
    title = f" Overall — {n_episodes} episodes "
    print(f"  {C.BWHITE}║{C.BOLD}{title.center(inner)}{C.RST}{C.BWHITE}║{C.RST}")
    print(f"  {C.BWHITE}╠{'─' * inner}╣{C.RST}")
    _row(
        "success rate", f"{rc}{C.BOLD}{n_successes}/{n_episodes}  ({rate:.1f}%){C.RST}"
    )
    if total_agreement is not None and total_steps:
        agr_pct = total_agreement / total_steps * 100
        agr_col = (
            C.BGREEN if agr_pct >= 70 else (C.BYELLOW if agr_pct >= 40 else C.BRED)
        )
        _row(
            "teacher agree",
            f"{agr_col}{C.BOLD}{total_agreement}/{total_steps}  ({agr_pct:.1f}%){C.RST}",
        )
    _row("avg entropy", f"{C.BCYAN}{C.BOLD}{avg_h:.4f}{C.RST} bits")
    _row("avg perplexity", f"{C.BCYAN}{C.BOLD}{avg_p:.3f}{C.RST}")
    _row("total steps", f"{C.BWHITE}{len(all_entropies)}{C.RST}")
    print(f"  {C.BWHITE}╚{'═' * inner}╝{C.RST}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────


def run(args: argparse.Namespace) -> None:
    # ── Header ───────────────────────────────────────────────────────────────
    print(f"\n  {C.BCYAN}{C.BOLD}╔{'═' * BOX_W}╗{C.RST}")
    print(
        f"  {C.BCYAN}{C.BOLD}║{'MiniFEARL  —  Action Distribution Inspector'.center(BOX_W)}║{C.RST}"
    )
    print(f"  {C.BCYAN}{C.BOLD}╚{'═' * BOX_W}╝{C.RST}\n")

    # ── Environment ──────────────────────────────────────────────────────────
    env, _ = create_environment("playground", num_envs=1, render=args.render)
    obs_space = getattr(env, "single_observation_space", env.observation_space)
    act_space = getattr(env, "single_action_space", env.action_space)
    n_actions = act_space.n
    h_max = math.log2(n_actions)
    labels = (
        ACTION_NAMES[:n_actions]
        if n_actions <= len(ACTION_NAMES)
        else [f"A{i}" for i in range(n_actions)]
    )

    # ── Student policy ────────────────────────────────────────────────────────
    root = os.path.dirname(os.path.abspath(__file__))
    policy = MiniFEARL(observation_space=obs_space, action_space=act_space)

    if not args.random:
        ckpt = args.checkpoint or DEFAULT_CKPT
        ckpt_abs = os.path.join(root, ckpt)
        if os.path.exists(ckpt_abs):
            policy.load_state_dict(torch.load(ckpt_abs, map_location="cpu"))
            print(f"  student    : {C.BWHITE}{ckpt_abs}{C.RST}")
        else:
            print(
                f"  {C.BYELLOW}checkpoint not found ({ckpt_abs}) — using random weights{C.RST}"
            )
    else:
        print(f"  {C.BYELLOW}--random flag set: using untrained weights{C.RST}")

    policy.eval()
    device = policy.device

    # ── Teacher (MLP oracle) ──────────────────────────────────────────────────
    teacher: MLP | None = None
    mlp_ckpt_abs = os.path.join(root, args.mlp_checkpoint)
    if os.path.exists(mlp_ckpt_abs):
        sd = torch.load(mlp_ckpt_abs, map_location="cpu")
        hidden_dim = sd["action_head.0.bias"].shape[0]
        teacher = MLP(
            observation_space=obs_space, action_space=act_space, hidden_dim=hidden_dim
        )
        teacher.load_state_dict(sd)
        teacher.eval()
        print(f"  teacher    : {C.BWHITE}{mlp_ckpt_abs}{C.RST}")
    else:
        print(
            f"  {C.BYELLOW}MLP checkpoint not found ({mlp_ckpt_abs}) — teacher disabled{C.RST}"
        )

    mode_str = (
        f"{C.BYELLOW}stochastic{C.RST}"
        if not args.deterministic
        else f"{C.BGREEN}deterministic{C.RST}"
    )
    print(f"  mode       : {mode_str}")
    print(f"  actions    : {C.BWHITE}{' | '.join(labels)}{C.RST}")
    print(
        f"  H_max      : {C.BWHITE}{h_max:.4f} bits{C.RST}  (uniform over {n_actions} actions)"
    )
    print(f"  episodes   : {C.BWHITE}{args.episodes}{C.RST}")
    print(f"  print every: {C.BWHITE}{args.every} step(s){C.RST}\n")

    # ── Column legend ─────────────────────────────────────────────────────────
    legend = (
        "  step │ "
        + "  ".join(
            f"{'★' if i == 0 else ' '}{name:<5}[{'─' * BAR_W}  pct%]"
            for i, name in enumerate(labels)
        )
        + " │ H(bits)  Perp"
    )
    print(f"  {C.DIM}{legend}{C.RST}")
    print(f"  {C.DIM}{'─' * (len(legend) - 4)}{C.RST}")

    # ── Episode loop ─────────────────────────────────────────────────────────
    all_entropies: list[float] = []
    all_perplexities: list[float] = []
    n_successes = 0
    total_agreement = 0
    total_steps_all = 0

    for ep in range(1, args.episodes + 1):
        obs, _ = env.reset()
        prompt = _decode_prompt(obs)

        ep_entropies: list[float] = []
        ep_perplexities: list[float] = []
        ep_action_counts = [0] * n_actions
        ep_agreement = 0
        step = 0
        success = False

        print(
            f"\n  {C.BMAGENTA}{C.BOLD}── Episode {ep}/{args.episodes}"
            f'  │  "{prompt}"{C.RST}'
        )

        done = False
        while not done:
            obs_t = _obs_to_tensors(obs, device)
            action, probs = step_policy(policy, obs_t, args.deterministic)

            # Teacher oracle
            teacher_action: int | None = None
            if teacher is not None:
                obs_t_teacher = _obs_to_tensors(obs, teacher.device)
                teacher_action = get_teacher_action(teacher, obs_t_teacher)
                if action == teacher_action:
                    ep_agreement += 1

            h_bits = float(-np.sum(probs * np.log2(probs + 1e-12)))
            perp = float(2.0**h_bits)

            ep_entropies.append(h_bits)
            ep_perplexities.append(perp)
            ep_action_counts[action] += 1
            step += 1

            if step % args.every == 0:
                print_step_line(
                    step,
                    probs,
                    action,
                    labels,
                    h_bits,
                    perp,
                    h_max,
                    teacher_action=teacher_action,
                )

            obs, _, terminated, truncated, info = env.step(np.array([action]))
            terminated = np.asarray(terminated, dtype=bool).reshape(-1)
            truncated = np.asarray(truncated, dtype=bool).reshape(-1)

            if np.any(terminated | truncated):
                done = True
                if "final_info" in info:
                    success = bool(
                        float(np.asarray(info["final_info"]["success"]).flat[0]) > 0
                    )
                else:
                    success = bool(float(np.asarray(info["success"]).flat[0]) > 0)

        all_entropies.extend(ep_entropies)
        all_perplexities.extend(ep_perplexities)
        total_steps_all += step
        if teacher is not None:
            total_agreement += ep_agreement
        if success:
            n_successes += 1

        print_episode_summary(
            ep,
            args.episodes,
            success,
            step,
            prompt,
            ep_entropies,
            ep_perplexities,
            ep_action_counts,
            labels,
            h_max,
            agreement_steps=(ep_agreement if teacher is not None else None),
        )

    # ── Overall ───────────────────────────────────────────────────────────────
    if args.episodes > 1:
        print_overall_summary(
            args.episodes,
            n_successes,
            all_entropies,
            all_perplexities,
            total_agreement=(total_agreement if teacher is not None else None),
            total_steps=(total_steps_all if teacher is not None else None),
        )

    env.close()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Inspect MiniFEARL's per-step action distribution on playground."
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help=f"Path to a MiniFEARL .pth file (default: {DEFAULT_CKPT}).",
    )
    p.add_argument(
        "--random",
        action="store_true",
        help="Use random (untrained) weights instead of a checkpoint.",
    )
    p.add_argument(
        "--stochastic",
        dest="deterministic",
        action="store_false",
        default=True,
        help="Sample from the distribution instead of taking the argmax.",
    )
    p.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Number of episodes to run (default: 3).",
    )
    p.add_argument(
        "--every",
        type=int,
        default=1,
        help="Print distribution every N steps (default: 1).",
    )
    p.add_argument(
        "--mlp-checkpoint",
        default=DEFAULT_MLP_CKPT,
        dest="mlp_checkpoint",
        help=f"Path to the MLP teacher .pth file (default: {DEFAULT_MLP_CKPT}).",
    )
    p.add_argument(
        "--render",
        action="store_true",
        help="Enable visual rendering.",
    )
    return p.parse_args()


if __name__ == "__main__":
    run(_parse_args())
