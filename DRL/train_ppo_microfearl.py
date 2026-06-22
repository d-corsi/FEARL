"""PPO training for MicroFEARL-DRL on PyStretchNav — no teacher, no probes.

Observations : prompt (128-D byte sequence) + safety (20-D sensor).
Actions      : Discrete(3) — rotate-left, rotate-right, straight.
Algorithm    : PPO-clip + GAE, same hyper-parameters as train_ppo.py.

Run from repo root:
    python DRL/train_ppo_microfearl.py [--num-envs 8] [--total-steps 3000000]

Logs:  DRL/ppo_microfearl.log
Ckpts: checkpoints/MicroFEARL_pystretch_drl.pth
"""

from __future__ import annotations

import argparse
import atexit
import os
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from architecture.microfearl_drl_policy import MicroFEARLDRL
from utils.env_factory import create_environment

# SmolVLAFEARL is imported lazily in main() to avoid loading transformers/peft
# when they are not needed.


# ── Rollout buffer ─────────────────────────────────────────────────────────────

class ObsDictRolloutBuffer:
    """Stores one PPO rollout for n_envs parallel environments.

    Keeps prompt and safety as separate tensors so the policy's
    dict-observation API is preserved throughout.  When image_shape is
    provided, images are stored on CPU as uint8 to minimise GPU memory use.
    """

    def __init__(
        self,
        n_steps: int,
        n_envs: int,
        prompt_dim: int,
        safety_dim: int,
        device: torch.device,
        image_shape: tuple | None = None,
    ):
        self.n_steps     = n_steps
        self.n_envs      = n_envs
        self.device      = device
        self.image_shape = image_shape
        N, E = n_steps, n_envs

        self.prompts    = torch.zeros((N, E, prompt_dim), device=device)
        self.safety     = torch.zeros((N, E, safety_dim), device=device)
        self.actions    = torch.zeros((N, E), dtype=torch.long, device=device)
        self.log_probs  = torch.zeros((N, E), device=device)
        self.rewards    = torch.zeros((N, E), device=device)
        self.values     = torch.zeros((N, E), device=device)
        self.terminated = torch.zeros((N, E), device=device)
        self.truncated  = torch.zeros((N, E), device=device)
        self.images = (
            torch.zeros((N, E, *image_shape), dtype=torch.uint8)
            if image_shape is not None else None
        )
        self._step = 0

    def add(self, prompt, safety, action, log_prob, reward, value, terminated, truncated,
            image=None):
        self.prompts[self._step]    = prompt
        self.safety[self._step]     = safety
        self.actions[self._step]    = action
        self.log_probs[self._step]  = log_prob
        self.rewards[self._step]    = reward
        self.values[self._step]     = value
        self.terminated[self._step] = terminated
        self.truncated[self._step]  = truncated
        if self.images is not None and image is not None:
            img_cpu = image if isinstance(image, torch.Tensor) else torch.tensor(image)
            self.images[self._step] = img_cpu.cpu().to(torch.uint8)
        self._step += 1

    def compute_gae(
        self,
        last_value: torch.Tensor,
        last_terminated: torch.Tensor,
        gamma: float,
        gae_lambda: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        adv      = torch.zeros_like(self.rewards)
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
        obs = {
            "prompt": self.prompts.view(n, -1),
            "safety": self.safety.view(n, -1),
        }
        if self.images is not None:
            obs["image"] = self.images.view(n, *self.image_shape)  # stays on CPU
        return obs, self.actions.view(n), self.log_probs.view(n), returns.view(n), advantages.view(n)

    def reset(self):
        self._step = 0


# ── PPO update ─────────────────────────────────────────────────────────────────

def ppo_update(
    policy: nn.Module,
    optimizer: Adam,
    obs: dict,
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
    micro_batch_size: int = 0,
) -> tuple[float, float, float]:
    n = actions.shape[0]
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    pol_losses, val_losses, ent_vals = [], [], []
    use_micro = micro_batch_size > 0 and micro_batch_size < batch_size

    for _ in range(n_epochs):
        perm = torch.randperm(n, device=actions.device)
        for start in range(0, n - batch_size + 1, batch_size):
            idx = perm[start : start + batch_size]

            if not use_micro:
                obs_b = {k: v[idx.to(v.device)] for k, v in obs.items()}
                values, new_lp, entropy = policy.evaluate_actions(obs_b, actions[idx])
                values = values.squeeze(-1)

                ratio    = torch.exp(new_lp - old_log_probs[idx])
                adv_b    = advantages[idx]
                pol_loss = -torch.min(
                    ratio * adv_b,
                    torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * adv_b,
                ).mean()
                val_loss = F.mse_loss(values, returns[idx])
                ent_loss = entropy.mean()

                loss = pol_loss + vf_coef * val_loss - ent_coef * ent_loss
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                optimizer.step()

                pol_losses.append(pol_loss.item())
                val_losses.append(val_loss.item())
                ent_vals.append(ent_loss.item())
            else:
                # Gradient accumulation: process micro-batches, accumulate gradients,
                # then take one optimizer step. Each micro-batch loss is weighted by
                # its fraction of the full mini-batch so gradients are identical to
                # processing the full batch at once.
                optimizer.zero_grad()
                pol_loss_acc = val_loss_acc = ent_loss_acc = 0.0

                for mb_start in range(0, batch_size, micro_batch_size):
                    mb_end  = min(mb_start + micro_batch_size, batch_size)
                    mb_idx  = idx[mb_start:mb_end]
                    weight  = (mb_end - mb_start) / batch_size

                    obs_mb = {k: v[mb_idx.to(v.device)] for k, v in obs.items()}
                    vals_mb, lp_mb, ent_mb = policy.evaluate_actions(obs_mb, actions[mb_idx])
                    vals_mb = vals_mb.squeeze(-1)

                    ratio_mb = torch.exp(lp_mb - old_log_probs[mb_idx])
                    adv_mb   = advantages[mb_idx]
                    pl_mb    = -torch.min(
                        ratio_mb * adv_mb,
                        torch.clamp(ratio_mb, 1.0 - clip_range, 1.0 + clip_range) * adv_mb,
                    ).mean()
                    vl_mb = F.mse_loss(vals_mb, returns[mb_idx])
                    el_mb = ent_mb.mean()

                    loss_mb = (pl_mb + vf_coef * vl_mb - ent_coef * el_mb) * weight
                    loss_mb.backward()

                    pol_loss_acc += pl_mb.item() * weight
                    val_loss_acc += vl_mb.item() * weight
                    ent_loss_acc += el_mb.item() * weight

                torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                optimizer.step()

                pol_losses.append(pol_loss_acc)
                val_losses.append(val_loss_acc)
                ent_vals.append(ent_loss_acc)

    return float(np.mean(pol_losses)), float(np.mean(val_losses)), float(np.mean(ent_vals))


# ── Evaluation ─────────────────────────────────────────────────────────────────

def evaluate(env, policy: nn.Module, device: torch.device, n_episodes: int,
             deterministic: bool = True, use_image: bool = False) -> float:
    policy.eval()
    obs, _ = env.reset()
    results: list[float] = []

    while len(results) < n_episodes:
        prompt_t = torch.tensor(np.asarray(obs["prompt"]), dtype=torch.float32, device=device)
        safety_t = torch.tensor(np.asarray(obs["safety"]), dtype=torch.float32, device=device)
        obs_dict = {"prompt": prompt_t, "safety": safety_t}
        if use_image:
            obs_dict["image"] = torch.tensor(np.asarray(obs["image"]), dtype=torch.uint8)
        with torch.no_grad():
            action, _, _ = policy(obs_dict, deterministic=deterministic)
        obs, _, terminated, truncated, info = env.step(action.cpu().numpy())

        done = np.asarray(terminated) | np.asarray(truncated)
        if np.any(done):
            succ = np.asarray(info["final_info"]["success"])
            for i in range(env.num_envs):
                if done[i] and len(results) < n_episodes:
                    results.append(float(succ[i]))

    policy.train()
    return float(np.mean(results)) * 100.0


# ── Argument parsing ───────────────────────────────────────────────────────────

def parse_args():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(
        description="PPO — MicroFEARL-DRL on PyStretchNav (prompt + safety, no teacher)"
    )
    p.add_argument("--env",           type=str,   default="pystretch",
                   choices=["pystretch"])
    p.add_argument("--num-envs",      type=int,   default=8,          dest="num_envs")
    p.add_argument("--total-steps",   type=int,   default=3_000_000,  dest="total_steps")
    p.add_argument("--n-steps",       type=int,   default=256,        dest="n_steps",
                   help="Rollout length per env before each PPO update.")
    p.add_argument("--n-epochs",      type=int,   default=5,          dest="n_epochs")
    p.add_argument("--batch-size",    type=int,   default=512,        dest="batch_size")
    p.add_argument("--lr",            type=float, default=3e-4)
    p.add_argument("--gamma",         type=float, default=0.99)
    p.add_argument("--gae-lambda",    type=float, default=0.95,       dest="gae_lambda")
    p.add_argument("--clip-range",    type=float, default=0.2,        dest="clip_range")
    p.add_argument("--vf-coef",       type=float, default=0.5,        dest="vf_coef")
    p.add_argument("--ent-coef",       type=float, default=0.01,      dest="ent_coef")
    p.add_argument("--ent-coef-final", type=float, default=0.0,       dest="ent_coef_final")
    p.add_argument("--max-grad-norm", type=float, default=0.5,        dest="max_grad_norm")
    # Policy selection
    p.add_argument("--policy", type=str, default="microfearl",
                   choices=["microfearl", "smolvla"],
                   help="Policy architecture. 'microfearl': lightweight byte-transformer. "
                        "'smolvla': SmolVLA-200M VLM backbone + LoRA.")
    # MicroFEARL architecture (used when --policy microfearl)
    p.add_argument("--lang-embed-dim", type=int,  default=32,         dest="lang_embed_dim")
    p.add_argument("--backbone-depth", type=int,  default=2,          dest="backbone_depth")
    p.add_argument("--context-dim",    type=int,  default=8,          dest="context_dim")
    p.add_argument("--hidden-dim",     type=int,  default=64,         dest="hidden_dim")
    p.add_argument("--dropout",        type=float, default=0.1)
    # SmolVLAFEARL architecture (used when --policy smolvla)
    p.add_argument("--smolvla-model",  type=str,
                   default="HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
                   dest="smolvla_model",
                   help="HuggingFace model ID or local path for SmolVLAFEARL backbone. "
                        "Use SmolVLM2-500M-Video-Instruct to match the exact SmolVLA base.")
    p.add_argument("--lora-r",         type=int,  default=8,          dest="lora_r")
    p.add_argument("--lora-alpha",     type=int,  default=16,         dest="lora_alpha")
    p.add_argument("--lora-dropout",   type=float, default=0.05,      dest="lora_dropout")
    p.add_argument("--smolvla-hidden", type=int,  default=256,        dest="smolvla_hidden",
                   help="Hidden dim of the action trunk on top of the VLM feature.")
    p.add_argument("--vlm-proj-dim",  type=int,  default=16,         dest="vlm_proj_dim",
                   help="Projection dim from VLM hidden state to action trunk input (default: 16).")
    p.add_argument("--use-image", action="store_true", dest="use_image",
                   help="Feed the top-down image obs through SmolVLM2's vision encoder "
                        "(--policy smolvla only). Slower but adds visual context.")
    p.add_argument("--vlm-micro-batch", type=int, default=0, dest="vlm_micro_batch",
                   help="Micro-batch size for gradient accumulation inside ppo_update "
                        "(SmolVLA only). Splits each PPO mini-batch into chunks of this "
                        "size and accumulates gradients, keeping peak VLM activation "
                        "memory proportional to micro_batch_size rather than batch_size. "
                        "0 = disabled (default). Recommended: 8.")
    # Reward shaping
    p.add_argument("--wrong-goal-penalty", type=float, default=0.0, dest="wrong_goal_penalty",
                   help="Extra reward penalty when agent is within GOAL_THRESHOLD of a "
                        "non-target goal circle (default: 0.0 — disabled).")
    # Eval / saving
    p.add_argument("--eval-every",    type=int,   default=None,       dest="eval_every")
    p.add_argument("--eval-episodes", type=int,   default=100,        dest="eval_episodes")
    p.add_argument("--save",          type=str,
                   default=os.path.join(os.path.dirname(here), "checkpoints", "MicroFEARL_pystretch_drl.pth"))
    p.add_argument("--seed",          type=int,   default=None)
    p.add_argument("--async-envs",  action="store_true", dest="async_envs",
                   help="Use gym.vector.AsyncVectorEnv for true CPU parallelism "
                        "(pystretch only).")
    p.add_argument("--stochastic-eval", action="store_true", dest="stochastic_eval",
                   help="Run evaluation with stochastic sampling instead of argmax.")
    p.add_argument("--step-penalty", type=float, default=-0.0001, dest="step_penalty",
                   help="Per-step reward when neither goal nor collision (default: -0.0001).")
    p.add_argument("--dt", type=float, default=None,
                   help="Physics sub-step duration in seconds (default: env default 0.3). "
                        "Scales robot speed per action: displacement = v × dt × ACTION_REPEAT.")
    p.add_argument("--init-checkpoint", type=str, default=None, dest="init_checkpoint",
                   help="Path to a .pth checkpoint to initialise weights from "
                        "(MicroFEARLDRL or DAgger MicroFEARL; missing keys are skipped).")
    return p.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────────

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

    print(f"\n{'='*60}")
    print(f"  PPO — {args.policy.upper()} on {args.env}  (no teacher, no probes)")
    print(f"{'='*60}")
    print(f"  device        : {device}")
    print(f"  policy        : {args.policy}")
    print(f"  num_envs      : {args.num_envs}")
    print(f"  total_steps   : {args.total_steps:,}")
    print(f"  steps/update  : {steps_per_update:,}  ({n_updates} updates)")
    if args.policy == "microfearl":
        print(f"  lang_embed    : {args.lang_embed_dim}  context: {args.context_dim}  hidden: {args.hidden_dim}")
        print(f"  backbone_depth: {args.backbone_depth}")
    else:
        print(f"  smolvla_model : {args.smolvla_model}")
        print(f"  lora          : r={args.lora_r}  alpha={args.lora_alpha}  dropout={args.lora_dropout}")
        print(f"  trunk_hidden  : {args.smolvla_hidden}  vlm_proj: {args.vlm_proj_dim}")
        if args.vlm_micro_batch > 0:
            n_accum = max(1, args.batch_size // args.vlm_micro_batch)
            print(f"  micro_batch   : {args.vlm_micro_batch}  ({n_accum}× grad accum per mini-batch)")
    print(f"  lr            : {args.lr}")
    print(f"  dt            : {args.dt if args.dt is not None else '0.3 (default)'}")
    print(f"  step_penalty  : {args.step_penalty}")
    if args.wrong_goal_penalty != 0.0:
        print(f"  wrong_goal_pen: {args.wrong_goal_penalty}")
    print(f"{'='*60}\n")

    async_envs = args.async_envs and args.env == "pystretch"
    print(f"Building {args.env} ({args.num_envs} envs"
          + (" — async" if async_envs else "") + ") …")
    env, _ = create_environment(args.env, num_envs=args.num_envs, render=False,
                                async_envs=async_envs, dt=args.dt,
                                step_penalty=args.step_penalty,
                                wrong_goal_penalty=args.wrong_goal_penalty)
    atexit.register(env.close)  # ensure workers are killed even on exception / OOM

    obs_space = getattr(env, "single_observation_space", env.observation_space)
    act_space = getattr(env, "single_action_space",    env.action_space)

    prompt_dim = obs_space["prompt"].shape[0]   # 128
    safety_dim = obs_space["safety"].shape[0]   # 20

    if args.policy == "microfearl":
        policy = MicroFEARLDRL(
            observation_space=obs_space,
            action_space=act_space,
            lang_embed_dim=args.lang_embed_dim,
            backbone_depth=args.backbone_depth,
            context_dim=args.context_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            seed=args.seed,
        ).to(device)
    else:
        from architecture.smolvla_fearl import SmolVLAFEARL
        policy = SmolVLAFEARL(
            observation_space=obs_space,
            action_space=act_space,
            smolvla_model=args.smolvla_model,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            hidden_dim=args.smolvla_hidden,
            vlm_proj_dim=args.vlm_proj_dim,
            dropout=args.dropout,
            use_image=args.use_image,
        ).to(device)

    n_trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    n_total     = sum(p.numel() for p in policy.parameters())
    print(f"  {args.policy} trainable params : {n_trainable:,}  (total: {n_total:,})")

    if args.init_checkpoint:
        ckpt = torch.load(args.init_checkpoint, map_location=device)
        missing, unexpected = policy.load_state_dict(ckpt, strict=False)
        loaded = len(ckpt) - len(missing)
        print(f"  init checkpoint : {args.init_checkpoint}")
        print(f"  weights loaded  : {loaded}/{len(ckpt)} keys transferred"
              + (f"  (skipped: {missing})" if missing else ""))
    print()

    # Optimise only trainable parameters (LoRA weights + trunk/heads for smolvla,
    # or all params for microfearl).
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = Adam(trainable_params, lr=args.lr)
    use_image = getattr(args, "use_image", False) and args.policy == "smolvla"
    image_shape = tuple(obs_space["image"].shape) if use_image else None
    buffer    = ObsDictRolloutBuffer(args.n_steps, args.num_envs, prompt_dim, safety_dim,
                                     device, image_shape=image_shape)

    def save_checkpoint(path: str) -> None:
        if args.policy == "smolvla":
            # Save only trainable params (LoRA + trunk/heads) to keep file small.
            trainable_keys = {n for n, p in policy.named_parameters() if p.requires_grad}
            ckpt = {k: v for k, v in policy.state_dict().items() if k in trainable_keys}
        else:
            ckpt = policy.state_dict()
        torch.save(ckpt, path)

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
    is_smolvla      = (args.policy == "smolvla")

    for update in range(1, n_updates + 1):

        # ── Collect rollout ───────────────────────────────────────────────────
        policy.eval()
        buffer.reset()
        # Step 0 of every rollout forces a full VLM cache refresh so embeddings
        # reflect the current (post-update) LoRA weights; later steps only
        # refresh envs whose episode just ended (prompt/image changed on reset).
        rollout_prev_done = torch.ones(args.num_envs, dtype=torch.bool, device=device)

        for _ in range(args.n_steps):
            prompt_t = torch.tensor(np.asarray(obs["prompt"]), dtype=torch.float32, device=device)
            safety_t = torch.tensor(np.asarray(obs["safety"]), dtype=torch.float32, device=device)
            obs_dict = {"prompt": prompt_t, "safety": safety_t}
            image_t  = None
            if use_image:
                image_t = torch.tensor(np.asarray(obs["image"]), dtype=torch.uint8)
                obs_dict["image"] = image_t

            with torch.no_grad():
                if is_smolvla:
                    action, value, log_prob = policy(obs_dict, deterministic=False,
                                                     rollout_done=rollout_prev_done)
                else:
                    action, value, log_prob = policy(obs_dict, deterministic=False)

            obs, reward, terminated, truncated, info = env.step(action.cpu().numpy())
            total_steps += args.num_envs

            term_t  = torch.tensor(np.asarray(terminated, dtype=np.float32), device=device)
            trunc_t = torch.tensor(np.asarray(truncated,  dtype=np.float32), device=device)
            done_np = np.asarray(terminated) | np.asarray(truncated)
            rollout_prev_done = torch.tensor(done_np, dtype=torch.bool, device=device)

            buffer.add(
                prompt_t,
                safety_t,
                action,
                log_prob,
                torch.tensor(np.asarray(reward, dtype=np.float32), device=device),
                value.squeeze(-1),
                term_t,
                trunc_t,
                image=image_t,
            )
            last_terminated = term_t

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

        # ── Bootstrap value for last obs ──────────────────────────────────────
        prompt_t = torch.tensor(np.asarray(obs["prompt"]), dtype=torch.float32, device=device)
        safety_t = torch.tensor(np.asarray(obs["safety"]), dtype=torch.float32, device=device)
        boot_dict = {"prompt": prompt_t, "safety": safety_t}
        if use_image:
            boot_dict["image"] = torch.tensor(np.asarray(obs["image"]), dtype=torch.uint8)
        with torch.no_grad():
            _, last_value, _ = policy(boot_dict, deterministic=False)
        last_value = last_value.squeeze(-1)

        returns, advantages = buffer.compute_gae(
            last_value, last_terminated, args.gamma, args.gae_lambda
        )

        # ── PPO update ────────────────────────────────────────────────────────
        obs_f, actions_f, lp_f, returns_f, adv_f = buffer.flat(returns, advantages)

        frac     = total_steps / args.total_steps
        ent_coef = args.ent_coef + (args.ent_coef_final - args.ent_coef) * frac

        policy.train()
        pol_loss, val_loss, entropy = ppo_update(
            policy, optimizer, obs_f, actions_f, lp_f, returns_f, adv_f,
            n_epochs=args.n_epochs,
            batch_size=args.batch_size,
            clip_range=args.clip_range,
            vf_coef=args.vf_coef,
            ent_coef=ent_coef,
            max_grad_norm=args.max_grad_norm,
            micro_batch_size=args.vlm_micro_batch,
        )

        del obs_f, actions_f, lp_f, returns_f, adv_f, returns, advantages
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ── Log ───────────────────────────────────────────────────────────────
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

        # ── Periodic eval ─────────────────────────────────────────────────────
        if total_steps >= next_eval_at:
            eval_sr = evaluate(env, policy, device, args.eval_episodes,
                               deterministic=not args.stochastic_eval,
                               use_image=use_image)
            tag = "  ★ new best" if eval_sr > best_eval_sr else ""
            print(f"\n  ── EVAL @ {total_steps:,} ──  success rate: {eval_sr:.1f}%{tag}\n")
            if eval_sr > best_eval_sr:
                best_eval_sr = eval_sr
                save_checkpoint(args.save)
            next_eval_at += args.eval_every
            obs, _ = env.reset()
            last_terminated = torch.zeros(args.num_envs, device=device)

    # Final evaluation at true end of training.
    final_sr = evaluate(env, policy, device, args.eval_episodes,
                        deterministic=not args.stochastic_eval)
    tag = "  ★ new best" if final_sr > best_eval_sr else ""
    print(f"\n  ── EVAL @ {total_steps:,} (final) ──  success rate: {final_sr:.1f}%{tag}\n")
    if final_sr > best_eval_sr:
        torch.save(policy.state_dict(), args.save)

    elapsed = time.time() - t0
    print(f"Done in {elapsed/60:.1f} min. Best SR: {best_eval_sr:.1f}%  Checkpoint → {args.save}")


if __name__ == "__main__":
    main()
