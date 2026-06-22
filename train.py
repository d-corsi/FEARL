"""Train MiniFEARL via on-policy imitation learning from a pre-trained MLP teacher.

Algorithm
─────────
  Each epoch:
    1. Collect `collect_per_epoch` episodes using a β-mixture policy.
       β decays linearly from beta_start → 0 over all episodes.
       Teacher always provides the action label; β only controls who drives.
    2. Do one full shuffled pass over the collected transitions (batch_size chunks).
    3. Discard the data.  Repeat.

  This avoids the 800x repetition of the old reservoir buffer and gives an
  honest accuracy signal (each sample is seen roughly once per epoch).

Loss options
────────────
  ce  : cross-entropy on hard teacher labels + optional entropy bonus
  kl  : KL divergence against teacher's soft distribution (no entropy bonus)

Both modes include an auxiliary probe loss that predicts
  [agent_pos(2), goal_pos(2), goal_dir(2)]  from the context embedding.

Usage
─────
  python train.py --env playground --mlp-checkpoint checkpoints/MLP_playground_s099.pth

  # full options
  python train.py --env playground --mlp-checkpoint checkpoints/MLP_playground_s099.pth \\
      --dagger-episodes 4000 --collect-per-epoch 10 --eval-every 50 \\
      --loss-type ce --lambda-probe 0.3 --lambda-entropy 0.01 --dagger-beta 0.8 \\
      --save checkpoints/MiniFEARL_playground.pth --gif-path gifs/eval.gif
"""

from __future__ import annotations

import argparse
import os
import random
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from architecture.microfearl_policy import MicroFEARL
from architecture.minifearl_policy import MiniFEARL
from architecture.mlp_policy import MLP
from utils.checkpoints import build_teacher, save_student
from utils.common import extract_success, obs_to_tensors
from utils.console import C, acc_color, print_eval_box, print_header, progress_bar
from utils.env_factory import create_environment
from utils.gif import save_comparison_gif

warnings.filterwarnings("ignore", category=UserWarning, module=r"pygame\.pkgdata")
warnings.filterwarnings(
    "ignore", category=UserWarning, message=r".*pkg_resources is deprecated.*"
)
warnings.filterwarnings("ignore", category=UserWarning, message=r".*torch<2\.8\.0.*")


# ─────────────────────────────────────────────────────────────────────────────
#  Gradient step
# ─────────────────────────────────────────────────────────────────────────────


def gradient_step(
    student,
    optimizer: torch.optim.Optimizer,
    obs_t: dict,
    states_t: torch.Tensor,
    probe_target: torch.Tensor,
    actions_t: torch.Tensor,
    lambda_probe: float,
    lambda_entropy: float,
    loss_type: str = "ce",
    teacher: MLP | None = None,
) -> tuple[float, float, float, float, float]:
    """One supervised gradient step.

    Returns (action_loss, probe1_loss, probe2_loss, entropy, accuracy).
    MicroFEARL: probe1 = CE on target class (after context), probe2 = MSE on full state (after trunk).
    MiniFEARL:  probe1 = MSE on full state (after context), probe2 = 0.
    """
    context, safety = student.encode_context(obs_t)
    is_micro = isinstance(student, MicroFEARL)

    if is_micro:
        hidden = student.action_trunk(torch.cat([context, safety], dim=1))
        logits = student.action_logits(hidden)
    else:
        logits = student.action_head(torch.cat([context, safety], dim=1))

    dist = torch.distributions.Categorical(logits=logits)
    entropy = dist.entropy().mean()

    # --- Action imitation loss ---
    if loss_type == "kl":
        with torch.no_grad():
            teacher_logits = teacher.action_head(states_t.to(teacher.device)).to(
                logits.device
            )
            teacher_probs = F.softmax(teacher_logits, dim=-1)
        action_loss = F.kl_div(
            F.log_softmax(logits, dim=-1), teacher_probs, reduction="batchmean"
        )
        loss_entropy_term = 0.0
    else:  # "ce"
        action_loss = -dist.log_prob(actions_t).mean()
        loss_entropy_term = -lambda_entropy * entropy

    # --- Probe losses ---
    if is_micro:
        # probe_target is a Long class index; states_t is the full state for MSE
        probe1_loss = F.cross_entropy(student.target_probe(context), probe_target)
        probe2_loss = F.mse_loss(student.state_probe(hidden), states_t)
        probe_total = lambda_probe * (probe1_loss + probe2_loss)
        probe2_val = probe2_loss.item()
    else:
        # probe_target is the full state vector for MSE
        probe1_loss = F.mse_loss(student.state_probe(context), probe_target)
        probe_total = lambda_probe * probe1_loss
        probe2_val = 0.0

    loss = action_loss + probe_total + loss_entropy_term
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
    optimizer.step()

    with torch.no_grad():
        acc = (torch.argmax(logits, dim=1) == actions_t).float().mean().item()
    return action_loss.item(), probe1_loss.item(), probe2_val, entropy.item(), acc


# ─────────────────────────────────────────────────────────────────────────────
#  Student evaluation
# ─────────────────────────────────────────────────────────────────────────────


def evaluate_student(
    env,
    student: MiniFEARL,
    device: torch.device,
    n_episodes: int = 50,
) -> tuple[int, int, int, int]:
    """Run n_episodes deterministically.  Returns (successes, collisions, timeouts, n_episodes)."""
    done_count = success_count = collision_count = timeout_count = 0
    obs, _ = env.reset()

    while done_count < n_episodes:
        with torch.no_grad():
            action = student.forward(obs_to_tensors(obs, device), deterministic=True)[0]
        obs, _, terminated, truncated, info = env.step(action.cpu().numpy())

        terminated = np.asarray(terminated, dtype=bool).reshape(-1)
        truncated = np.asarray(truncated, dtype=bool).reshape(-1)
        done_mask = terminated | truncated

        if np.any(done_mask):
            success_mask = extract_success(info, done_mask)
            collision_mask = terminated & ~success_mask
            timeout_mask = truncated & ~success_mask

            remaining = n_episodes - done_count
            n_done = min(int(np.sum(done_mask)), remaining)
            n_succ = min(int(np.sum(success_mask)), n_done)
            n_coll = min(int(np.sum(collision_mask)), n_done - n_succ)
            n_time = min(int(np.sum(timeout_mask)), n_done - n_succ - n_coll)
            done_count += n_done
            success_count += n_succ
            collision_count += n_coll
            timeout_count += n_time

    return success_count, collision_count, timeout_count, n_episodes


# ─────────────────────────────────────────────────────────────────────────────
#  DAgger training loop
# ─────────────────────────────────────────────────────────────────────────────


def stage_dagger(
    env,
    teacher: MLP,
    student: MiniFEARL,
    optimizer: torch.optim.Optimizer,
    *,
    env_name: str,
    n_episodes: int,
    collect_per_epoch: int,
    inner_epochs: int,
    eval_every: int,
    eval_episodes: int,
    batch_size: int,
    lambda_probe: float,
    lambda_entropy: float,
    loss_type: str,
    beta_start: float,
    beta_min: float = 0.2,
    device: torch.device,
    gif_path: str | None = None,
    save_path: str | None = None,
    use_obstacles: bool = True,
) -> None:
    """On-policy DAgger: collect → train K inner epochs → discard → repeat."""
    print_header("  DAGGER (on-policy)  ", C.BMAGENTA)
    n_epochs = max(1, n_episodes // collect_per_epoch)
    print(
        f"  {n_episodes} total episodes  │  "
        f"{collect_per_epoch} per epoch  │  "
        f"{n_epochs} epochs  │  "
        f"{inner_epochs} inner epoch(s)  │  "
        f"loss: {C.BWHITE}{loss_type}{C.RST}  │  "
        f"eval every {eval_every} ep  │  "
        f"β {beta_start:.2f} → {beta_min:.2f}  (episode-level)\n"
    )

    student.eval()
    obs, _ = env.reset()
    total_eps = 0
    best_sr = -1.0

    for epoch in range(1, n_epochs + 1):
        t = min(total_eps / max(n_episodes - 1, 1), 1.0)
        beta = beta_start + (beta_min - beta_start) * t  # linear decay to beta_min

        # ── Collect ──────────────────────────────────────────────────────────
        # MicroFEARL (pystretch) ignores images — skip storing them to save RAM.
        use_images = env_name == "playground"
        images, prompts, safeties, states, actions = [], [], [], [], []

        for _ in range(collect_per_epoch):
            # Episode-level β decision: one coin flip per episode, not per step.
            # Per-step mixing produces incoherent trajectories where the student's
            # spinning actions cancel the teacher's corrections — the robot never
            # makes consistent progress and all episodes time out.
            use_teacher_this_ep = np.random.random() < beta
            ep_done = False
            while not ep_done:
                obs_keys = None if use_images else ["prompt", "safety", "state"]
                obs_t_stu = obs_to_tensors(obs, device, keys=obs_keys)
                obs_t_tea = obs_to_tensors(obs, teacher.device, keys=obs_keys)

                with torch.no_grad():
                    student_action = student.forward(obs_t_stu, deterministic=False)[0]
                    teacher_action = teacher.forward(obs_t_tea, deterministic=True)[0]

                env_action = teacher_action if use_teacher_this_ep else student_action

                if use_images:
                    images.append(np.asarray(obs["image"])[0])
                prompts.append(np.asarray(obs["prompt"])[0])
                safeties.append(np.asarray(obs["safety"])[0])
                states.append(np.asarray(obs["state"])[0])
                actions.append(int(teacher_action.cpu().item()))

                obs, _, terminated, truncated, _ = env.step(env_action.cpu().numpy())
                if np.any(np.asarray(terminated | truncated, dtype=bool)):
                    ep_done = True

        total_eps += collect_per_epoch
        n_trans = len(actions)

        if n_trans < batch_size:
            continue

        # ── Train: K inner epochs over collected data ────────────────────────
        obs_buf = {
            "prompt": np.stack(prompts),
            "safety": np.stack(safeties),
        }
        if use_images:
            obs_buf["image"] = np.stack(images)
        states_buf = np.stack(states)
        acts_buf = np.array(actions, dtype=np.int64)

        student.train()
        al_list, p1_list, p2_list, ent_list, acc_list = [], [], [], [], []

        for _ in range(inner_epochs):
            perm = np.random.permutation(n_trans)
            for start in range(0, n_trans - batch_size + 1, batch_size):
                idx = perm[start : start + batch_size]
                obs_t = obs_to_tensors({k: v[idx] for k, v in obs_buf.items()}, device)
                states_t = torch.tensor(states_buf[idx], dtype=torch.float32, device=device)
                acts_t = torch.tensor(acts_buf[idx], dtype=torch.long, device=device)
                # playground/MiniFEARL: probe1 target = full state (MSE)
                # pystretch/MicroFEARL:   probe1 target = class index from one_hot (CE)
                #                       one_hot is at state indices 11:14
                if env_name == "playground":
                    probe_target = states_t
                else:
                    probe_target = states_t[:, 11:14].argmax(dim=1).long()
                al, p1, p2, ent, acc = gradient_step(
                    student,
                    optimizer,
                    obs_t,
                    states_t,
                    probe_target,
                    acts_t,
                    lambda_probe,
                    lambda_entropy,
                    loss_type=loss_type,
                    teacher=teacher,
                )
                al_list.append(al)
                p1_list.append(p1)
                p2_list.append(p2)
                ent_list.append(ent)
                acc_list.append(acc)

        student.eval()

        # ── Log ──────────────────────────────────────────────────────────────
        avg_acc = float(np.mean(acc_list)) if acc_list else 0.0
        p2_str = (
            f"  │  p2 {C.YELLOW}{np.mean(p2_list):.4f}{C.RST}" if any(p2_list) else ""
        )
        print(
            f"  {C.MAGENTA}[{progress_bar(epoch, n_epochs)}]{C.RST}"
            f"  ep {total_eps:>4}/{n_episodes}  β {C.DIM}{beta:.2f}{C.RST}"
            f"  │  act {C.CYAN}{np.mean(al_list):.4f}{C.RST}"
            f"  │  p1 {C.YELLOW}{np.mean(p1_list):.4f}{C.RST}"
            f"{p2_str}"
            f"  │  ent {C.BCYAN}{np.mean(ent_list):.3f}{C.RST}"
            f"  │  acc {acc_color(avg_acc)}{C.BOLD}{avg_acc * 100:5.1f}%{C.RST}"
            f"  │  n {C.BWHITE}{n_trans}{C.RST}"
        )

        # ── Periodic evaluation ───────────────────────────────────────────────
        if total_eps % eval_every == 0 or total_eps >= n_episodes:
            successes, collisions, timeouts, total = evaluate_student(
                env,
                student,
                device,
                n_episodes=eval_episodes,
            )
            print_eval_box(total_eps, successes, collisions, timeouts, total)
            sr = successes / max(total, 1)
            if save_path and sr > best_sr:
                best_sr = sr
                save_student(student, save_path)
                print(f"  {C.BGREEN}★ new best ({sr*100:.1f}%) → {save_path}{C.RST}")
            obs, _ = env.reset()
            if gif_path:
                save_comparison_gif(
                    env_name,
                    student,
                    teacher,
                    device,
                    gif_path.replace(".gif", f"_{total_eps:04d}.gif"),
                    n_episodes=10,
                    gif_fps=20,
                    use_obstacles=use_obstacles,
                )


# ─────────────────────────────────────────────────────────────────────────────
#  CLI and entry point
# ─────────────────────────────────────────────────────────────────────────────


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train MiniFEARL via on-policy imitation learning from a pre-trained MLP."
    )
    p.add_argument("--env", required=True, choices=["playground", "pystretch"])
    p.add_argument("--no-obstacles", action="store_true", dest="no_obstacles",
                   help="Disable obstacles in pystretch (default: with obstacles).")
    p.add_argument(
        "--mlp-checkpoint",
        required=True,
        dest="mlp_ckpt",
        help="Pre-trained MLP teacher checkpoint (.pth).",
    )

    # DAgger
    p.add_argument("--dagger-episodes", type=int, default=1000, dest="dag_ep")
    p.add_argument(
        "--collect-per-epoch",
        type=int,
        default=10,
        dest="collect_per_epoch",
        help="Episodes to collect before each training update (default: 10).",
    )
    p.add_argument(
        "--inner-epochs",
        type=int,
        default=4,
        dest="inner_epochs",
        help="Gradient passes over each collected batch before discarding (default: 4).",
    )
    p.add_argument("--eval-every", type=int, default=50, dest="eval_every")
    p.add_argument("--eval-episodes", type=int, default=50, dest="eval_episodes")
    p.add_argument(
        "--dagger-beta",
        type=float,
        default=0.5,
        dest="beta_start",
        help="Initial teacher-driving probability (default: 0.5).",
    )
    p.add_argument(
        "--dagger-beta-min",
        type=float,
        default=0.2,
        dest="beta_min",
        help="Minimum teacher-driving probability; β decays to this floor (default: 0.2).",
    )

    # Loss
    p.add_argument("--loss-type", default="ce", choices=["ce", "kl"], dest="loss_type")
    p.add_argument("--lambda-probe", type=float, default=0.3, dest="lambda_probe")
    p.add_argument(
        "--lambda-entropy",
        type=float,
        default=0.01,
        dest="lambda_entropy",
        help="Entropy bonus weight — CE mode only (default: 0.01).",
    )

    # Optimisation
    p.add_argument("--batch-size", type=int, default=128, dest="batch_size")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--dropout", type=float, default=0.1,
                   help="Dropout probability in ViT, backbone, and action head (default: 0.1).")
    p.add_argument("--seed", type=int, default=None, help="Global random seed (default: no seed).")
    p.add_argument("--device", default=None, help="cpu | cuda  (default: auto-detect).")

    # Output
    p.add_argument(
        "--save", default=None, help="Save trained weights to this .pth path."
    )
    p.add_argument(
        "--gif-path",
        default=None,
        dest="gif_path",
        help="Path prefix for evaluation GIFs, e.g. gifs/eval.gif",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    root = os.path.dirname(os.path.abspath(__file__))

    arch_name = "MiniFEARL" if args.env == "playground" else "MicroFEARL"  # pystretch → MicroFEARL
    print_header(f"  {arch_name} — Imitation Learning  ", C.BCYAN)
    print(f"  env              : {C.BWHITE}{args.env}{C.RST}")
    print(f"  architecture     : {C.BWHITE}{arch_name}{C.RST}")
    print(f"  device           : {C.BWHITE}{device}{C.RST}")
    print(f"  lr               : {C.BWHITE}{args.lr}{C.RST}")
    print(f"  batch_size       : {C.BWHITE}{args.batch_size}{C.RST}")
    print(f"  loss_type        : {C.BWHITE}{args.loss_type}{C.RST}")
    print(f"  lambda_probe     : {C.BWHITE}{args.lambda_probe}{C.RST}")
    print(
        f"  lambda_entropy   : {C.BWHITE}{args.lambda_entropy}{C.RST}"
        + (f"  {C.DIM}(ignored for kl){C.RST}" if args.loss_type == "kl" else "")
    )
    print(f"  dagger_beta      : {C.BWHITE}{args.beta_start}{C.RST} → {args.beta_min}")
    print(f"  dropout          : {C.BWHITE}{args.dropout}{C.RST}")
    print(f"  collect_per_epoch: {C.BWHITE}{args.collect_per_epoch}{C.RST}")
    print(f"  inner_epochs     : {C.BWHITE}{args.inner_epochs}{C.RST}")
    print(f"  eval_episodes    : {C.BWHITE}{args.eval_episodes}{C.RST}")
    print(f"  seed             : {C.BWHITE}{args.seed}{C.RST}")
    print(f"  teacher          : {C.BWHITE}{args.mlp_ckpt}{C.RST}\n")

    use_obstacles = not args.no_obstacles
    print(f"  use_obstacles    : {C.BWHITE}{use_obstacles}{C.RST}\n")
    env, _ = create_environment(args.env, num_envs=1, render=False, use_obstacles=use_obstacles)
    obs_space = getattr(env, "single_observation_space", env.observation_space)
    act_space = getattr(env, "single_action_space", env.action_space)

    teacher = build_teacher(os.path.join(root, args.mlp_ckpt), obs_space, act_space)
    if args.env == "playground":
        student = MiniFEARL(observation_space=obs_space, action_space=act_space, dropout=args.dropout, seed=args.seed).to(device)
    else:
        student = MicroFEARL(observation_space=obs_space, action_space=act_space, dropout=args.dropout, seed=args.seed).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)

    save_path = os.path.join(root, args.save) if args.save else None
    stage_dagger(
        env,
        teacher,
        student,
        optimizer,
        env_name=args.env,
        n_episodes=args.dag_ep,
        collect_per_epoch=args.collect_per_epoch,
        inner_epochs=args.inner_epochs,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        batch_size=args.batch_size,
        lambda_probe=args.lambda_probe,
        lambda_entropy=args.lambda_entropy,
        loss_type=args.loss_type,
        beta_start=args.beta_start,
        beta_min=args.beta_min,
        device=device,
        gif_path=args.gif_path,
        save_path=save_path,
        use_obstacles=use_obstacles,
    )

    # ── Final evaluation ──────────────────────────────────────────────────────
    print_header("  TRAINING COMPLETE  ", C.BGREEN)
    # Reload best checkpoint so the final number reflects the saved model, not
    # the last weights (which may have regressed as β decays).
    if save_path and os.path.exists(save_path):
        student.load_state_dict(torch.load(save_path, map_location=device))
        print(f"  {C.DIM}Reloaded best checkpoint for final eval{C.RST}")
    student.eval()
    successes, collisions, timeouts, total = evaluate_student(
        env,
        student,
        device,
        n_episodes=args.eval_episodes,
    )
    if args.gif_path:
        save_comparison_gif(
            args.env,
            student,
            teacher,
            device,
            args.gif_path.replace(".gif", "_final.gif"),
            n_episodes=10,
            gif_fps=20,
            use_obstacles=use_obstacles,
        )
    rate = successes / max(total, 1)
    print(f"  Final evaluation over {total} episodes:")
    print(
        f"    success   : {acc_color(rate)}{C.BOLD}{successes}/{total}  ({rate * 100:.1f}%){C.RST}"
    )
    print(f"    collision : {C.BRED}{collisions}/{total}{C.RST}")
    print(f"    timeout   : {C.BYELLOW}{timeouts}/{total}{C.RST}")

    if save_path:
        print(f"  Best checkpoint → {C.BWHITE}{save_path}{C.RST}")

    env.close()


if __name__ == "__main__":
    main()
