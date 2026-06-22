"""PPO training for the MLP policy on PyStretchNav.

Observations : state vector only (25-D; no images, no prompt).
Actions      : Discrete(3) — rotate-left, rotate-right, straight.
Algorithm    : Proximal Policy Optimization (PPO-clip + GAE).

Run from repo root:
    python DRL/train_ppo.py [--num-envs 8] [--total-steps 2000000]

Logs:  DRL/ppo.log
Ckpts: checkpoints/MLP_pystretch_s0.pth
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from architecture.mlp_policy import MLP
from utils.env_factory import create_environment


# ── Rollout buffer ────────────────────────────────────────────────────────────

class RolloutBuffer:
    """Stores one PPO rollout for n_envs parallel environments."""

    def __init__(self, n_steps: int, n_envs: int, state_dim: int, device: torch.device):
        self.n_steps = n_steps
        self.n_envs  = n_envs
        self.device  = device
        N, E = n_steps, n_envs
        self.states     = torch.zeros((N, E, state_dim), device=device)
        self.actions    = torch.zeros((N, E), dtype=torch.long, device=device)
        self.log_probs  = torch.zeros((N, E), device=device)
        self.rewards    = torch.zeros((N, E), device=device)
        self.values     = torch.zeros((N, E), device=device)
        # Track terminated and truncated separately for correct GAE bootstrap.
        self.terminated = torch.zeros((N, E), device=device)
        self.truncated  = torch.zeros((N, E), device=device)
        self._step = 0

    def add(self, state, action, log_prob, reward, value, terminated, truncated):
        self.states[self._step]     = state
        self.actions[self._step]    = action
        self.log_probs[self._step]  = log_prob
        self.rewards[self._step]    = reward
        self.values[self._step]     = value
        self.terminated[self._step] = terminated
        self.truncated[self._step]  = truncated
        self._step += 1

    def compute_gae(
        self,
        last_value: torch.Tensor,
        last_terminated: torch.Tensor,
        gamma: float,
        gae_lambda: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generalised Advantage Estimation.

        Terminated episodes get no value bootstrap (true terminal state).
        Truncated episodes still bootstrap — the episode was cut artificially.
        """
        adv = torch.zeros_like(self.rewards)
        last_gae = torch.zeros(self.n_envs, device=self.device)

        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                non_term = 1.0 - last_terminated.float()
                next_val = last_value
            else:
                non_term = 1.0 - self.terminated[t + 1]
                next_val = self.values[t + 1]

            delta    = self.rewards[t] + gamma * next_val * non_term - self.values[t]
            last_gae = delta + gamma * gae_lambda * non_term * last_gae
            adv[t]   = last_gae

        returns = adv + self.values
        return returns, adv

    def flat(self, returns: torch.Tensor, advantages: torch.Tensor):
        n = self.n_steps * self.n_envs
        return (
            self.states.view(n, -1),
            self.actions.view(n),
            self.log_probs.view(n),
            returns.view(n),
            advantages.view(n),
        )

    def reset(self):
        self._step = 0


# ── PPO update ────────────────────────────────────────────────────────────────

def ppo_update(
    policy: MLP,
    optimizer: Adam,
    states: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    returns: torch.Tensor,
    advantages: torch.Tensor,
    *,
    n_epochs: int,
    batch_size: int,
    clip_range: float,
    vf_coef: float,
    ent_coef: float,
    max_grad_norm: float,
) -> tuple[float, float, float]:
    n = states.shape[0]
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    pol_losses, val_losses, ent_vals = [], [], []

    for _ in range(n_epochs):
        perm = torch.randperm(n, device=states.device)
        for start in range(0, n - batch_size + 1, batch_size):
            idx = perm[start : start + batch_size]

            values, new_lp, entropy = policy.evaluate_actions(
                {"state": states[idx]}, actions[idx]
            )
            values = values.squeeze(-1)

            ratio     = torch.exp(new_lp - old_log_probs[idx])
            adv_b     = advantages[idx]
            pol_loss  = -torch.min(
                ratio * adv_b,
                torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * adv_b,
            ).mean()
            val_loss  = F.mse_loss(values, returns[idx])
            ent_loss  = entropy.mean()

            loss = pol_loss + vf_coef * val_loss - ent_coef * ent_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()

            pol_losses.append(pol_loss.item())
            val_losses.append(val_loss.item())
            ent_vals.append(ent_loss.item())

    return float(np.mean(pol_losses)), float(np.mean(val_losses)), float(np.mean(ent_vals))


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(env, policy: MLP, device: torch.device, n_episodes: int,
             deterministic: bool = True) -> float:
    """Run one episode per env slot; return success rate (0–100).

    Stopping at the first n_episodes completions biases the estimate toward
    successes (which finish faster than timeouts). Instead, wait until every
    parallel env has finished its first episode so each slot contributes once.
    """
    policy.eval()
    obs, _ = env.reset()

    done_mask = np.zeros(env.num_envs, dtype=bool)
    results: list[float] = []

    while not done_mask.all():
        state_t = torch.tensor(obs["state"], dtype=torch.float32, device=device)
        with torch.no_grad():
            action, _, _ = policy({"state": state_t}, deterministic=deterministic)
        obs, _, terminated, truncated, info = env.step(action.cpu().numpy())

        done = np.asarray(terminated) | np.asarray(truncated)
        if np.any(done):
            succ = np.asarray(info["final_info"]["success"])
            for i in range(env.num_envs):
                if done[i] and not done_mask[i]:
                    done_mask[i] = True
                    results.append(float(succ[i]))

    policy.train()
    return float(np.mean(results)) * 100.0


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description="PPO — MLP on PyStretchNav with obstacles")
    p.add_argument("--env",           type=str,   default="pystretch",
                   choices=["pystretch"],
                   help="Environment to train on (default: pystretch).")
    p.add_argument("--num-envs",      type=int,   default=8,          dest="num_envs",
                   help="Parallel environments (default: 8; use 8-16 for pystretch).")
    p.add_argument("--total-steps",   type=int,   default=2_000_000,  dest="total_steps")
    p.add_argument("--n-steps",       type=int,   default=256,        dest="n_steps",
                   help="Rollout length per env before each update (default: 256).")
    p.add_argument("--n-epochs",      type=int,   default=5,          dest="n_epochs",
                   help="PPO update epochs per rollout (default: 5).")
    p.add_argument("--batch-size",    type=int,   default=512,        dest="batch_size")
    p.add_argument("--lr",            type=float, default=3e-4)
    p.add_argument("--gamma",         type=float, default=0.99)
    p.add_argument("--gae-lambda",    type=float, default=0.95,       dest="gae_lambda")
    p.add_argument("--clip-range",    type=float, default=0.2,        dest="clip_range")
    p.add_argument("--vf-coef",       type=float, default=0.5,        dest="vf_coef")
    p.add_argument("--ent-coef",       type=float, default=0.01,       dest="ent_coef")
    p.add_argument("--ent-coef-final", type=float, default=0.0,        dest="ent_coef_final",
                   help="Final entropy coefficient after linear annealing (default: 0.0).")
    p.add_argument("--max-grad-norm", type=float, default=0.5,        dest="max_grad_norm")
    p.add_argument("--hidden-dim",    type=int,   default=256,        dest="hidden_dim",
                   help="MLP hidden layer width (default: 256; pretrained teacher used 32).")
    p.add_argument("--eval-every",    type=int,   default=None,       dest="eval_every",
                   help="Steps between evals. Default: total_steps // 5 (exactly 5 evals per run).")
    p.add_argument("--eval-episodes", type=int,   default=50,         dest="eval_episodes")
    p.add_argument("--save",             type=str,
                   default=os.path.join(os.path.dirname(here), "checkpoints", "MLP_pystretch_s0.pth"))
    p.add_argument("--init-checkpoint", type=str, default=None, dest="init_checkpoint",
                   help="Optional .pth to warm-start from (e.g. the obstacle-free MLP teacher).")
    p.add_argument("--seed",            type=int, default=None)
    p.add_argument("--async-envs",  action="store_true", dest="async_envs",
                   help="Use gym.vector.AsyncVectorEnv for true CPU parallelism "
                        "(pystretch only).")
    p.add_argument("--dt",           type=float, default=None,
                   help="Override PyStretchNav physics sub-step duration (default: env default 0.05).")
    p.add_argument("--step-penalty", type=float, default=-0.0001, dest="step_penalty",
                   help="Per-step reward when neither goal nor collision (default: -0.0001).")
    p.add_argument("--stochastic-eval", action="store_true", dest="stochastic_eval",
                   help="Run evaluation with stochastic sampling instead of argmax.")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.save), exist_ok=True)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    steps_per_update = args.n_steps * args.num_envs
    n_updates = args.total_steps // steps_per_update
    if args.eval_every is None:
        args.eval_every = args.total_steps // 5

    print(f"\n{'='*56}")
    print(f"  PPO — MLP on {args.env} (obstacles)")
    print(f"{'='*56}")
    print(f"  device        : {device}")
    print(f"  env           : {args.env}")
    print(f"  num_envs      : {args.num_envs}")
    print(f"  total_steps   : {args.total_steps:,}")
    print(f"  steps/update  : {steps_per_update:,}  ({n_updates} updates)")
    print(f"  hidden_dim    : {args.hidden_dim}")
    print(f"  lr            : {args.lr}")
    print(f"  init_ckpt     : {args.init_checkpoint or 'none (random init)'}")
    print(f"  dt override   : {args.dt if args.dt is not None else 'env default (0.3)'}")
    print(f"  step_penalty  : {args.step_penalty}")
    print(f"{'='*56}\n")

    async_envs = args.async_envs and args.env == "pystretch"
    print(f"Building {args.env} ({args.num_envs} envs"
          + (" — async" if async_envs else "") + ") …")
    env, _ = create_environment(args.env, num_envs=args.num_envs, render=False,
                                async_envs=async_envs, dt=args.dt,
                                step_penalty=args.step_penalty)

    obs_space = getattr(env, "single_observation_space", env.observation_space)
    act_space = getattr(env, "single_action_space",    env.action_space)
    state_dim = obs_space["state"].shape[0]

    # Optionally warm-start from a pretrained checkpoint.
    # hidden_dim always comes from --hidden-dim; if the checkpoint has a different
    # hidden_dim the weights are loaded with strict=False so only matching layers
    # are transferred (same as fine-tuning from a smaller teacher).
    hidden_dim = args.hidden_dim
    init_ckpt  = None
    if args.init_checkpoint:
        init_ckpt = torch.load(args.init_checkpoint, map_location="cpu")
        ckpt_hidden = init_ckpt["action_head.0.bias"].shape[0]
        print(f"  init checkpoint : {args.init_checkpoint}  "
              f"(ckpt hidden_dim={ckpt_hidden}, model hidden_dim={hidden_dim})")

    policy    = MLP(observation_space=obs_space, action_space=act_space,
                    hidden_dim=hidden_dim).to(device)
    if init_ckpt is not None:
        missing, unexpected = policy.load_state_dict(init_ckpt, strict=False)
        loaded = [k for k in init_ckpt if k not in missing]
        print(f"  Weights loaded: {len(loaded)}/{len(init_ckpt)} layers transferred"
              f"{(' (size mismatch on ' + str(len(missing)) + ' layers)') if missing else ''}.\n")

    optimizer = Adam(policy.parameters(), lr=args.lr)
    buffer    = RolloutBuffer(args.n_steps, args.num_envs, state_dim, device)

    # Rolling episode stats from training.
    ep_successes  = deque(maxlen=200)
    ep_collisions = deque(maxlen=200)
    ep_rewards    = deque(maxlen=200)
    cur_ep_rew    = np.zeros(args.num_envs, dtype=np.float32)

    obs, _ = env.reset()
    last_terminated = torch.zeros(args.num_envs, device=device)
    next_eval_at    = args.eval_every
    best_eval_sr    = -1.0
    total_steps     = 0
    t0              = time.time()

    for update in range(1, n_updates + 1):

        # ── Collect rollout ───────────────────────────────────────────────
        policy.eval()
        buffer.reset()

        for _ in range(args.n_steps):
            state_t = torch.tensor(obs["state"], dtype=torch.float32, device=device)
            with torch.no_grad():
                action, value, log_prob = policy({"state": state_t}, deterministic=False)

            obs, reward, terminated, truncated, info = env.step(action.cpu().numpy())
            total_steps += args.num_envs

            term_t  = torch.tensor(np.asarray(terminated, dtype=np.float32), device=device)
            trunc_t = torch.tensor(np.asarray(truncated,  dtype=np.float32), device=device)
            done_np = np.asarray(terminated) | np.asarray(truncated)

            buffer.add(
                state_t,
                action,
                log_prob,
                torch.tensor(np.asarray(reward, dtype=np.float32), device=device),
                value.squeeze(-1),
                term_t,
                trunc_t,
            )
            last_terminated = term_t

            # Accumulate per-env rewards and flush on episode end.
            rew_np = np.asarray(reward, dtype=np.float32)
            cur_ep_rew += rew_np
            if np.any(done_np):
                succ = np.asarray(info["final_info"]["success"])
                coll = np.asarray(info["final_info"]["collision"])
                for i in range(args.num_envs):
                    if done_np[i]:
                        ep_successes.append(float(succ[i]))
                        ep_collisions.append(float(coll[i]))
                        ep_rewards.append(float(cur_ep_rew[i]))
                        cur_ep_rew[i] = 0.0

        # ── Bootstrap value for last obs ──────────────────────────────────
        state_t = torch.tensor(obs["state"], dtype=torch.float32, device=device)
        with torch.no_grad():
            _, last_value, _ = policy({"state": state_t}, deterministic=False)
        last_value = last_value.squeeze(-1)

        returns, advantages = buffer.compute_gae(
            last_value, last_terminated, args.gamma, args.gae_lambda
        )

        # ── PPO update ────────────────────────────────────────────────────
        states_f, actions_f, lp_f, returns_f, adv_f = buffer.flat(returns, advantages)

        frac = total_steps / args.total_steps
        ent_coef = args.ent_coef + (args.ent_coef_final - args.ent_coef) * frac

        policy.train()
        pol_loss, val_loss, entropy = ppo_update(
            policy, optimizer, states_f, actions_f, lp_f, returns_f, adv_f,
            n_epochs=args.n_epochs,
            batch_size=args.batch_size,
            clip_range=args.clip_range,
            vf_coef=args.vf_coef,
            ent_coef=ent_coef,
            max_grad_norm=args.max_grad_norm,
        )

        # ── Free rollout tensors explicitly ───────────────────────────────
        del states_f, actions_f, lp_f, returns_f, adv_f, returns, advantages
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ── Log ───────────────────────────────────────────────────────────
        if update % 10 == 0:
            fps = total_steps / (time.time() - t0)
            sr  = np.mean(ep_successes)  * 100 if ep_successes  else 0.0
            cr  = np.mean(ep_collisions) * 100 if ep_collisions else 0.0
            rew = np.mean(ep_rewards)          if ep_rewards     else 0.0
            print(
                f"  step {total_steps:>9,}  upd {update:>5}  "
                f"pol {pol_loss:+.4f}  val {val_loss:.4f}  ent {entropy:.3f}  ec {ent_coef:.4f}  "
                f"rew {rew:+.3f}  sr {sr:5.1f}%  col {cr:5.1f}%  {fps:.0f} fps"
            )

        # ── Periodic eval ─────────────────────────────────────────────────
        if total_steps >= next_eval_at:
            eval_sr = evaluate(env, policy, device, args.eval_episodes,
                               deterministic=not args.stochastic_eval)
            tag = "  ★ new best" if eval_sr > best_eval_sr else ("  ★ equal best" if eval_sr == best_eval_sr else "")
            print(f"\n  ── EVAL @ {total_steps:,} ──  success rate: {eval_sr:.1f}%{tag}\n")
            if eval_sr >= best_eval_sr:
                best_eval_sr = eval_sr
                torch.save(policy.state_dict(), args.save)
            next_eval_at += args.eval_every
            # Re-sync env state so the next rollout starts clean.
            obs, _ = env.reset()
            last_terminated = torch.zeros(args.num_envs, device=device)

    # Always evaluate at the true end of training.
    final_sr = evaluate(env, policy, device, args.eval_episodes,
                        deterministic=not args.stochastic_eval)
    tag = "  ★ new best" if final_sr > best_eval_sr else ("  ★ equal best" if final_sr == best_eval_sr else "")
    print(f"\n  ── EVAL @ {total_steps:,} (final) ──  success rate: {final_sr:.1f}%{tag}\n")
    if final_sr >= best_eval_sr:
        best_eval_sr = final_sr
        torch.save(policy.state_dict(), args.save)

    env.close()
    elapsed = time.time() - t0
    print(f"Done in {elapsed/60:.1f} min. Best SR: {best_eval_sr:.1f}%  Checkpoint → {args.save}")


if __name__ == "__main__":
    main()
