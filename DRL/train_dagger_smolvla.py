"""DAgger training for SmolVLAFEARL with ComboFEARL as teacher.

Teacher : ComboFEARL (frozen) — provides expert actions + goal-ID labels.
Student : SmolVLAFEARL — VLM backbone (frozen + LoRA) + 16-D projection + action trunk.
Probe   : target_probe Linear(vlm_proj_dim → 3) predicts goal_id from projected features.

Loss = CE(action imitation) + λ_probe·CE(goal-id probe) − λ_entropy·H(π)

The VLM rollout cache is active during collection (refreshes once per episode,
not per step), so collection cost is ~1 VLM call per episode regardless of length.
Gradient steps run the full VLM with LoRA gradients (no caching).

Usage:
    nohup python -u DRL/train_dagger_smolvla.py \\
      --env pystretch \\
      --teacher-checkpoint checkpoints/ComboFEARL_pystretch.pth \\
      --dagger-episodes 2000 \\
      --lambda-probe 0.3 --lambda-entropy 0.01 \\
      --smolvla-model HuggingFaceTB/SmolVLM2-256M-Video-Instruct \\
      --lora-r 8 --lora-alpha 16 --lora-dropout 0.05 \\
      --vlm-proj-dim 16 --smolvla-hidden 256 \\
      --save checkpoints/SmolVLAFEARL_dagger.pth \\
      > DRL/logs/smolvla_dagger.log 2>&1 &
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from architecture.combo_fearl import ComboFEARL
from architecture.smolvla_fearl import SmolVLAFEARL
from utils.env_factory import create_environment


# ── Helpers ────────────────────────────────────────────────────────────────────

def _obs_to_tensors(obs: dict, device: torch.device) -> dict:
    """Convert a single-env obs dict (numpy arrays with leading batch dim) to tensors."""
    return {
        "prompt": torch.tensor(np.asarray(obs["prompt"]), dtype=torch.float32, device=device),
        "safety": torch.tensor(np.asarray(obs["safety"]), dtype=torch.float32, device=device),
    }


def _acc_str(acc: float) -> str:
    if acc >= 0.8:
        return f"\033[92m{acc*100:5.1f}%\033[0m"
    if acc >= 0.5:
        return f"\033[93m{acc*100:5.1f}%\033[0m"
    return f"\033[91m{acc*100:5.1f}%\033[0m"


# ── Gradient step ──────────────────────────────────────────────────────────────

def gradient_step(
    student: SmolVLAFEARL,
    optimizer: torch.optim.Optimizer,
    obs_t: dict,
    goal_ids: torch.Tensor,
    actions_t: torch.Tensor,
    lambda_probe: float,
    lambda_entropy: float,
) -> tuple[float, float, float, float, float]:
    """One supervised gradient step.

    Returns (action_loss, probe_loss, entropy, action_acc, probe_acc).
    """
    vlm_proj, safety = student.encode_proj(obs_t)
    hidden  = student.action_trunk(torch.cat([vlm_proj, safety], dim=1))
    logits  = student.action_logits(hidden)

    dist         = torch.distributions.Categorical(logits=logits)
    entropy      = dist.entropy().mean()
    action_loss  = -dist.log_prob(actions_t).mean()
    probe_loss   = F.cross_entropy(student.target_probe(vlm_proj), goal_ids)

    loss = action_loss + lambda_probe * probe_loss - lambda_entropy * entropy
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(student.parameters(), 1.0)
    optimizer.step()

    with torch.no_grad():
        action_acc = (logits.argmax(1) == actions_t).float().mean().item()
        probe_acc  = (student.target_probe(vlm_proj).argmax(1) == goal_ids).float().mean().item()

    return action_loss.item(), probe_loss.item(), entropy.item(), action_acc, probe_acc


# ── Evaluation ─────────────────────────────────────────────────────────────────

def evaluate(env, student: SmolVLAFEARL, device: torch.device, n_episodes: int) -> float:
    student.eval()
    obs, _ = env.reset()
    results: list[float] = []
    ep_start = True

    while len(results) < n_episodes:
        obs_t = _obs_to_tensors(obs, device)
        done_t = torch.tensor([ep_start], dtype=torch.bool, device=device)
        with torch.no_grad():
            action, _, _ = student(obs_t, deterministic=True, rollout_done=done_t)
        obs, _, terminated, truncated, info = env.step(action.cpu().numpy())

        done = bool(np.asarray(terminated)[0] or np.asarray(truncated)[0])
        ep_start = done
        if done and len(results) < n_episodes:
            succ = bool(np.asarray(info["final_info"]["success"])[0])
            results.append(float(succ))

    student.train()
    return float(np.mean(results)) * 100.0


# ── DAgger loop ────────────────────────────────────────────────────────────────

def stage_dagger(
    env,
    teacher: ComboFEARL,
    student: SmolVLAFEARL,
    optimizer: torch.optim.Optimizer,
    *,
    n_episodes: int,
    collect_per_epoch: int,
    inner_epochs: int,
    eval_every: int,
    eval_episodes: int,
    batch_size: int,
    lambda_probe: float,
    lambda_entropy: float,
    beta_start: float,
    beta_min: float,
    device: torch.device,
    save_path: str | None,
) -> None:
    n_epochs = max(1, n_episodes // collect_per_epoch)
    print(f"\n  {n_episodes} episodes │ {collect_per_epoch}/epoch │ {n_epochs} epochs │ "
          f"β {beta_start:.2f}→{beta_min:.2f} │ λ_probe={lambda_probe} │ λ_ent={lambda_entropy}\n")

    teacher.eval()
    student.eval()
    total_eps = 0
    best_sr   = -1.0

    for epoch in range(1, n_epochs + 1):
        t    = min(total_eps / max(n_episodes - 1, 1), 1.0)
        beta = beta_start + (beta_min - beta_start) * t

        # ── Collect ───────────────────────────────────────────────────────────
        prompts, safeties, goal_ids_buf, actions_buf = [], [], [], []

        for _ in range(collect_per_epoch):
            use_teacher_ep = np.random.random() < beta
            obs, _ = env.reset()
            ep_start = True
            ep_done  = False

            while not ep_done:
                obs_t_stu = _obs_to_tensors(obs, device)
                obs_t_tea = _obs_to_tensors(obs, teacher.device)

                done_t = torch.tensor([ep_start], dtype=torch.bool, device=device)
                with torch.no_grad():
                    student_action = student(obs_t_stu, deterministic=False, rollout_done=done_t)[0]
                    teacher_action = teacher(obs_t_tea, deterministic=True)[0]
                    # Goal-ID label from teacher's classifier for probe supervision.
                    goal_id = teacher.classifier.predict(obs_t_tea["prompt"])  # (1,) long

                ep_start = False
                env_action = teacher_action if use_teacher_ep else student_action

                prompts.append(np.asarray(obs["prompt"])[0])
                safeties.append(np.asarray(obs["safety"])[0])
                goal_ids_buf.append(int(goal_id.cpu().item()))
                actions_buf.append(int(teacher_action.cpu().item()))

                obs, _, terminated, truncated, _ = env.step(env_action.cpu().numpy())
                done = bool(np.asarray(terminated)[0] or np.asarray(truncated)[0])
                if done:
                    ep_start = True
                    ep_done  = True

        total_eps += collect_per_epoch
        n_trans = len(actions_buf)
        if n_trans < batch_size:
            continue

        prompts_arr  = np.stack(prompts)
        safeties_arr = np.stack(safeties)
        goal_ids_arr = np.array(goal_ids_buf, dtype=np.int64)
        actions_arr  = np.array(actions_buf,  dtype=np.int64)

        # ── Train ─────────────────────────────────────────────────────────────
        student.train()
        al_list, pl_list, ent_list, aa_list, pa_list = [], [], [], [], []

        for _ in range(inner_epochs):
            perm = np.random.permutation(n_trans)
            for start in range(0, n_trans - batch_size + 1, batch_size):
                idx = perm[start : start + batch_size]
                obs_t = {
                    "prompt": torch.tensor(prompts_arr[idx],  dtype=torch.float32, device=device),
                    "safety": torch.tensor(safeties_arr[idx], dtype=torch.float32, device=device),
                }
                gids = torch.tensor(goal_ids_arr[idx], dtype=torch.long, device=device)
                acts = torch.tensor(actions_arr[idx],  dtype=torch.long, device=device)
                al, pl, ent, aa, pa = gradient_step(
                    student, optimizer, obs_t, gids, acts, lambda_probe, lambda_entropy
                )
                al_list.append(al); pl_list.append(pl); ent_list.append(ent)
                aa_list.append(aa); pa_list.append(pa)

        student.eval()

        # ── Log ───────────────────────────────────────────────────────────────
        print(
            f"  ep {total_eps:>4}/{n_episodes}  β {beta:.2f}"
            f"  │  act {np.mean(al_list):.4f}"
            f"  │  probe {np.mean(pl_list):.4f}"
            f"  │  ent {np.mean(ent_list):.3f}"
            f"  │  acc {_acc_str(float(np.mean(aa_list)))}"
            f"  │  probe_acc {_acc_str(float(np.mean(pa_list)))}"
            f"  │  n {n_trans}"
        )

        # ── Eval ──────────────────────────────────────────────────────────────
        if total_eps % eval_every == 0 or total_eps >= n_episodes:
            sr = evaluate(env, student, device, eval_episodes)
            tag = "  ★ new best" if sr > best_sr else ""
            print(f"\n  ── EVAL @ {total_eps} ──  success rate: {sr:.1f}%{tag}\n")
            if sr > best_sr:
                best_sr = sr
                if save_path:
                    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
                    # Save only trainable params (LoRA + proj + trunk/heads).
                    trainable_keys = {n for n, p in student.named_parameters() if p.requires_grad}
                    ckpt = {k: v for k, v in student.state_dict().items() if k in trainable_keys}
                    torch.save(ckpt, save_path)
                    print(f"  Saved → {save_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DAgger training: SmolVLAFEARL student + ComboFEARL teacher."
    )
    p.add_argument("--env",  default="pystretch", choices=["pystretch"])
    p.add_argument("--teacher-checkpoint", required=True, dest="teacher_ckpt",
                   help="Path to ComboFEARL .pth bundle.")
    # SmolVLA
    p.add_argument("--smolvla-model", default="HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
                   dest="smolvla_model")
    p.add_argument("--lora-r",        type=int,   default=8,   dest="lora_r")
    p.add_argument("--lora-alpha",    type=int,   default=16,  dest="lora_alpha")
    p.add_argument("--lora-dropout",  type=float, default=0.05, dest="lora_dropout")
    p.add_argument("--smolvla-hidden", type=int,  default=256, dest="smolvla_hidden")
    p.add_argument("--vlm-proj-dim",  type=int,   default=16,  dest="vlm_proj_dim")
    p.add_argument("--dropout",       type=float, default=0.1)
    # DAgger
    p.add_argument("--dagger-episodes",    type=int,   default=2000, dest="n_episodes")
    p.add_argument("--collect-per-epoch",  type=int,   default=10,   dest="collect_per_epoch")
    p.add_argument("--inner-epochs",       type=int,   default=4,    dest="inner_epochs")
    p.add_argument("--eval-every",         type=int,   default=100,  dest="eval_every")
    p.add_argument("--eval-episodes",      type=int,   default=50,   dest="eval_episodes")
    p.add_argument("--dagger-beta",        type=float, default=0.8,  dest="beta_start")
    p.add_argument("--dagger-beta-min",    type=float, default=0.2,  dest="beta_min")
    # Loss
    p.add_argument("--lambda-probe",   type=float, default=0.3,  dest="lambda_probe")
    p.add_argument("--lambda-entropy", type=float, default=0.01, dest="lambda_entropy")
    # Optimisation
    p.add_argument("--batch-size", type=int,   default=128, dest="batch_size")
    p.add_argument("--lr",         type=float, default=3e-4)
    p.add_argument("--seed",       type=int,   default=None)
    p.add_argument("--save",       type=str,   default=None)
    p.add_argument("--init-checkpoint", type=str, default=None, dest="init_ckpt",
                   help="Resume from a previously saved SmolVLAFEARL DAgger checkpoint.")
    p.add_argument("--step-penalty", type=float, default=-0.03, dest="step_penalty")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.seed is not None:
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"  SmolVLAFEARL DAgger — PyStretchNav")
    print(f"  teacher      : {args.teacher_ckpt}")
    print(f"  smolvla      : {args.smolvla_model}")
    print(f"  vlm_proj_dim : {args.vlm_proj_dim}  trunk: {args.smolvla_hidden}")
    print(f"  device       : {device}")
    print(f"  lr           : {args.lr}  batch: {args.batch_size}")
    print(f"{'='*60}")

    env, _ = create_environment(
        args.env, num_envs=1, render=False, async_envs=False,
        step_penalty=args.step_penalty,
    )
    obs_space = getattr(env, "single_observation_space", env.observation_space)
    act_space = getattr(env, "single_action_space",    env.action_space)

    teacher = ComboFEARL.from_checkpoint(args.teacher_ckpt, obs_space, act_space)
    teacher.eval()
    print(f"  Teacher loaded: {args.teacher_ckpt}")

    student = SmolVLAFEARL(
        observation_space=obs_space,
        action_space=act_space,
        smolvla_model=args.smolvla_model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        hidden_dim=args.smolvla_hidden,
        vlm_proj_dim=args.vlm_proj_dim,
        dropout=args.dropout,
    ).to(device)

    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location=device)
        missing, unexpected = student.load_state_dict(ckpt, strict=False)
        print(f"  Resumed from {args.init_ckpt}  ({len(ckpt)} keys, {len(missing)} missing)")

    n_trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"  Student trainable params: {n_trainable:,}")

    optimizer = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-4,
    )

    stage_dagger(
        env, teacher, student, optimizer,
        n_episodes=args.n_episodes,
        collect_per_epoch=args.collect_per_epoch,
        inner_epochs=args.inner_epochs,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        batch_size=args.batch_size,
        lambda_probe=args.lambda_probe,
        lambda_entropy=args.lambda_entropy,
        beta_start=args.beta_start,
        beta_min=args.beta_min,
        device=device,
        save_path=args.save,
    )

    print(f"\nDone. Best checkpoint → {args.save}")
    env.close()


if __name__ == "__main__":
    main()
