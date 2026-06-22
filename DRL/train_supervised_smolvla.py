"""Supervised goal-ID classifier training for SmolVLAFEARL.

Trains only: LoRA + vlm_proj + target_probe
Frozen     : VLM backbone weights

Input data: environments/prompts/stretch_goal_prompts.yaml
            (30 text prompts, 10 per goal-ID — no environment rollout needed)

Loss: cross-entropy on target_probe(vlm_proj(VLM(prompt))) vs true goal_id

This is the clean version for the paper ablation: SmolVLA as a language backbone
that classifies the active goal, then hands off to the frozen ComboFEARL MLP.

Usage:
    python DRL/train_supervised_smolvla.py \\
      --epochs 200 --lr 3e-4 \\
      --save checkpoints/SmolVLAClassifier.pth

    # warm-start from a DAgger checkpoint (optional)
    python DRL/train_supervised_smolvla.py \\
      --init-checkpoint checkpoints/SmolVLAFEARL_dagger.pth \\
      --epochs 100 \\
      --save checkpoints/SmolVLAClassifier.pth
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from architecture.smolvla_fearl import SmolVLAFEARL
from utils.env_factory import create_environment

REPO_ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS_YAML = os.path.join(REPO_ROOT, "environments", "prompts", "stretch_goal_prompts.yaml")


# ── Dataset ───────────────────────────────────────────────────────────────────

def _encode_prompt(text: str, max_len: int = 128) -> np.ndarray:
    """UTF-8 text → float32 byte array length max_len (zero-padded)."""
    raw = text.encode("utf-8")[:max_len]
    arr = np.zeros(max_len, dtype=np.float32)
    arr[:len(raw)] = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
    return arr


def load_dataset(yaml_path: str) -> tuple[np.ndarray, np.ndarray]:
    """YAML → (prompts float32 [N,128], goal_ids int64 [N])."""
    with open(yaml_path) as f:
        data = yaml.safe_load(f)
    prompts, labels = [], []
    for goal_id, texts in data.items():
        for text in texts:
            prompts.append(_encode_prompt(text))
            labels.append(int(goal_id))
    return np.stack(prompts), np.array(labels, dtype=np.int64)


# ── Eval ──────────────────────────────────────────────────────────────────────

def evaluate(smolvla: SmolVLAFEARL, prompts: np.ndarray, labels: np.ndarray,
             device: torch.device, batch_size: int = 32) -> float:
    smolvla.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(labels), batch_size):
            p = torch.tensor(prompts[start:start + batch_size], device=device)
            g = torch.tensor(labels[start:start + batch_size], device=device)
            vlm    = smolvla._encode_prompts(p).float()
            logits = smolvla.target_probe(smolvla.vlm_proj(vlm))
            correct += (logits.argmax(1) == g).sum().item()
    smolvla.train()
    return correct / len(labels) * 100.0


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Supervised SmolVLA goal-ID classifier.")
    p.add_argument("--smolvla-model", default="HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
                   dest="smolvla_model")
    p.add_argument("--lora-r",        type=int,   default=8,    dest="lora_r")
    p.add_argument("--lora-alpha",    type=int,   default=16,   dest="lora_alpha")
    p.add_argument("--lora-dropout",  type=float, default=0.05, dest="lora_dropout")
    p.add_argument("--vlm-proj-dim",  type=int,   default=16,   dest="vlm_proj_dim")
    p.add_argument("--epochs",        type=int,   default=200)
    p.add_argument("--batch-size",    type=int,   default=5,    dest="batch_size",
                   help="Batch size (default: 5 — dataset only has 30 samples).")
    p.add_argument("--lr",            type=float, default=3e-4)
    p.add_argument("--freeze-lora",   action="store_true", dest="freeze_lora",
                   help="Freeze LoRA weights and train only vlm_proj + target_probe (~9K params). "
                        "Recommended for small datasets — the base VLM already understands color words.")
    p.add_argument("--save",          type=str,
                   default=os.path.join(REPO_ROOT, "checkpoints", "SmolVLAClassifier.pth"))
    p.add_argument("--init-checkpoint", type=str, default=None, dest="init_ckpt",
                   help="Warm-start from an existing SmolVLA checkpoint (e.g. DAgger run).")
    p.add_argument("--seed",          type=int,   default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print("  SmolVLA Supervised Goal-ID Classifier")
    print(f"  model      : {args.smolvla_model}")
    print(f"  vlm_proj   : {args.vlm_proj_dim}D")
    print(f"  epochs     : {args.epochs}   batch: {args.batch_size}   lr: {args.lr}")
    print(f"  device     : {device}")
    print(f"{'='*60}\n")

    # Dataset — no env needed
    prompts, labels = load_dataset(PROMPTS_YAML)
    counts = {int(g): int((labels == g).sum()) for g in np.unique(labels)}
    print(f"  Dataset: {len(labels)} prompts  {counts}\n")

    # Build SmolVLAFEARL — need obs/act space for constructor
    env, _ = create_environment("pystretch", num_envs=1, render=False)
    obs_space = getattr(env, "single_observation_space", env.observation_space)
    act_space = getattr(env, "single_action_space",    env.action_space)
    env.close()

    smolvla = SmolVLAFEARL(
        observation_space=obs_space,
        action_space=act_space,
        smolvla_model=args.smolvla_model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        vlm_proj_dim=args.vlm_proj_dim,
    ).to(device)

    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location=device)
        smolvla.load_state_dict(ckpt, strict=False)
        print(f"  Warm-started from {args.init_ckpt}\n")

    if args.freeze_lora:
        # Freeze LoRA — only vlm_proj + target_probe remain trainable (~9K params).
        # The base VLM already understands color words; no fine-tuning needed.
        for name, p in smolvla.named_parameters():
            if "vlm_proj" not in name and "target_probe" not in name:
                p.requires_grad_(False)

    n_trainable = sum(p.numel() for p in smolvla.parameters() if p.requires_grad)
    mode = "vlm_proj + target_probe only" if args.freeze_lora else "LoRA + vlm_proj + target_probe"
    print(f"  Trainable params: {n_trainable:,}  ({mode})\n")

    optimizer = torch.optim.AdamW(
        [p for p in smolvla.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-4,
    )

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        smolvla.train()
        perm = np.random.permutation(len(labels))
        epoch_loss, n_correct, n_total = 0.0, 0, 0

        for start in range(0, len(labels) - args.batch_size + 1, args.batch_size):
            idx      = perm[start:start + args.batch_size]
            prompt_t = torch.tensor(prompts[idx], device=device)
            label_t  = torch.tensor(labels[idx],  device=device)

            vlm    = smolvla._encode_prompts(prompt_t).float()
            logits = smolvla.target_probe(smolvla.vlm_proj(vlm))
            loss   = F.cross_entropy(logits, label_t)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(smolvla.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_correct  += (logits.argmax(1) == label_t).sum().item()
            n_total    += len(idx)

        acc = n_correct / max(n_total, 1) * 100.0
        tag = ""
        if acc > best_acc:
            best_acc = acc
            os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
            trainable_keys = {n for n, p in smolvla.named_parameters() if p.requires_grad}
            torch.save(
                {k: v for k, v in smolvla.state_dict().items() if k in trainable_keys},
                args.save,
            )
            tag = "  ★ saved"

        if epoch % 20 == 0 or epoch == 1 or acc >= 99.9:
            print(f"  epoch {epoch:>4}/{args.epochs}  loss {epoch_loss:.4f}  acc {acc:5.1f}%{tag}")
        if acc >= 99.9:
            print("  100% accuracy reached — stopping early.")
            break

    print(f"\n  Best accuracy : {best_acc:.1f}%")
    print(f"  Checkpoint    : {args.save}\n")


if __name__ == "__main__":
    main()
