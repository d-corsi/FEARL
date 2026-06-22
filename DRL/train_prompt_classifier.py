"""Train a PromptGoalClassifier from stretch_goal_prompts.yaml.

The classifier learns to predict which of 3 goal IDs (red=0, green=1, blue=2)
a given text prompt refers to.  All training data comes directly from the YAML
— no environment rollouts needed.

After training, saves a single bundle checkpoint that ComboFEARL can load:
    {
        "classifier":       PromptGoalClassifier state dict,
        "mlp":              MLP state dict (copied from --mlp-checkpoint),
        "mlp_hidden_dim":   int,
        "classifier_kwargs": dict,
    }

Usage
-----
    python DRL/train_prompt_classifier.py \\
        --mlp-checkpoint checkpoints/MLP_pystretch_dt0300.pth \\
        --mlp-hidden-dim 256 \\
        --save checkpoints/ComboFEARL_pystretch.pth
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from architecture.combo_fearl import PromptGoalClassifier

PROMPT_MAX_LEN: int = 128
YAML_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "environments",
    "prompts",
    "stretch_goal_prompts.yaml",
)


def encode_prompt(text: str) -> np.ndarray:
    """Encode prompt string to a fixed-length uint8 array (same as PyStretchNav)."""
    enc = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)[:PROMPT_MAX_LEN]
    if enc.shape[0] < PROMPT_MAX_LEN:
        enc = np.concatenate(
            [enc, np.zeros(PROMPT_MAX_LEN - enc.shape[0], dtype=np.uint8)]
        )
    return enc.astype(np.float32)


def load_dataset(yaml_path: str) -> tuple[torch.Tensor, torch.Tensor]:
    with open(yaml_path) as fh:
        goal_dict = yaml.safe_load(fh)

    prompts, labels = [], []
    for goal_id, texts in goal_dict.items():
        for text in texts:
            prompts.append(encode_prompt(text))
            labels.append(int(goal_id))

    return (
        torch.tensor(np.stack(prompts), dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
    )


def parse_args():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description="Train PromptGoalClassifier from YAML")
    p.add_argument(
        "--mlp-checkpoint",
        required=True,
        dest="mlp_checkpoint",
        help="Path to the pretrained MLP .pth (bundled into the output).",
    )
    p.add_argument(
        "--mlp-hidden-dim",
        type=int,
        default=256,
        dest="mlp_hidden_dim",
        help="Hidden dim of the pretrained MLP (must match the checkpoint).",
    )
    p.add_argument(
        "--save",
        type=str,
        default=os.path.join(
            os.path.dirname(here), "checkpoints", "ComboFEARL_pystretch.pth"
        ),
        help="Output bundle checkpoint path.",
    )
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4, dest="weight_decay")
    p.add_argument("--lang-embed-dim", type=int, default=32, dest="lang_embed_dim")
    p.add_argument("--backbone-depth", type=int, default=2, dest="backbone_depth")
    p.add_argument("--backbone-heads", type=int, default=2, dest="backbone_heads")
    p.add_argument("--context-dim", type=int, default=16, dest="context_dim")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    prompts, labels = load_dataset(YAML_PATH)
    prompts = prompts.to(device)
    labels = labels.to(device)
    n = len(labels)
    print(f"Dataset: {n} prompts, {labels.max().item() + 1} classes")

    classifier_kwargs = dict(
        lang_embed_dim=args.lang_embed_dim,
        backbone_depth=args.backbone_depth,
        backbone_heads=args.backbone_heads,
        context_dim=args.context_dim,
        dropout=args.dropout,
    )
    model = PromptGoalClassifier(**classifier_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"PromptGoalClassifier parameters: {n_params:,}")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        logits = model(prompts)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                preds = model(prompts).argmax(dim=-1)
            acc = (preds == labels).float().mean().item() * 100
            print(f"  epoch {epoch:>5}  loss {loss.item():.4f}  acc {acc:.1f}%")
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            # if acc >= 100.0 and epoch > 1000:
            #     print("  Perfect accuracy — stopping early.")
            #     break

    print(f"\nBest accuracy: {best_acc:.1f}%")

    # Print per-class accuracy
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = model(prompts).argmax(dim=-1).cpu()
    labels_cpu = labels.cpu()
    for cls_id in range(labels.max().item() + 1):
        mask = labels_cpu == cls_id
        cls_acc = (preds[mask] == labels_cpu[mask]).float().mean().item() * 100
        print(f"  class {cls_id}: {cls_acc:.1f}%  ({mask.sum()} samples)")

    # Bundle with MLP checkpoint
    mlp_state = torch.load(args.mlp_checkpoint, map_location="cpu")

    bundle = {
        "classifier": best_state,
        "mlp": mlp_state,
        "mlp_hidden_dim": args.mlp_hidden_dim,
        "classifier_kwargs": classifier_kwargs,
    }
    torch.save(bundle, args.save)
    print(f"\nBundle saved → {args.save}")


if __name__ == "__main__":
    main()
