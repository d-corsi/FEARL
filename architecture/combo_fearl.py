"""ComboFEARL — prompt + safety → frozen MLP action head.

Architecture
------------
1. PromptGoalClassifier  (trained, frozen at ComboFEARL inference time)
   Byte embedding + Transformer (CLS) → 3-class goal-ID logits.
   Identical backbone to MicroFEARL so the two are directly comparable.

2. Feature reconstructor  (analytical, zero parameters)
   Given goal_id from the classifier and safety20 from the env, reconstructs
   the three features the MLP needs but safety20 omits:

       safety20 = [pos_xy(2) | yaw(1) | tgt_norm(6) | lidar(11)]
       state25  = [pos_xy(2) | yaw(1) | heading(1) | dist(1)
                   | tgt_norm(6) | one_hot(3) | lidar(11)]

   Heading and distance are computed analytically by denormalising the robot
   position, target positions, and yaw, then re-normalising the result using
   the same formulas as PyStretchNav._build_state().

3. Pretrained MLP  (frozen action head)
   Receives state25 and returns Discrete(3) actions exactly as during training.

External interface
------------------
Both inputs are the same as MicroFEARL — no extra info required from the user.
    obs["prompt"]  (B, 128) uint8-as-float32
    obs["safety"]  (B, 20)  float32

Checkpoint format
-----------------
A single .pth bundle produced by DRL/train_prompt_classifier.py:
    {
        "classifier":      PromptGoalClassifier state_dict,
        "mlp":             MLP state_dict,
        "mlp_hidden_dim":  int,
        "classifier_kwargs": dict,   # lang_embed_dim, backbone_depth, …
    }
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Prompt → Goal-ID classifier ───────────────────────────────────────────────

class PromptGoalClassifier(nn.Module):
    """Byte-level prompt encoder that predicts which of N_TARGETS is active."""

    PROMPT_MAX_LEN: int = 128

    def __init__(
        self,
        lang_embed_dim: int = 32,
        backbone_depth: int = 2,
        backbone_heads: int = 2,
        context_dim: int = 16,
        n_targets: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.prompt_embed     = nn.Embedding(256, lang_embed_dim)
        self.prompt_pos_embed = nn.Parameter(
            torch.zeros(1, self.PROMPT_MAX_LEN, lang_embed_dim)
        )

        seq_len = 1 + self.PROMPT_MAX_LEN
        self.cls_token         = nn.Parameter(torch.zeros(1, 1, lang_embed_dim))
        self.backbone_pos_embed = nn.Parameter(torch.zeros(1, seq_len, lang_embed_dim))
        self.backbone = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=lang_embed_dim,
                nhead=backbone_heads,
                dim_feedforward=lang_embed_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=backbone_depth,
            enable_nested_tensor=False,
        )
        self.backbone_norm = nn.LayerNorm(lang_embed_dim)
        self.context_proj  = nn.Sequential(
            nn.Linear(lang_embed_dim, context_dim),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(context_dim, n_targets)
        self._init_weights()

    def forward(self, prompt: torch.Tensor) -> torch.Tensor:
        """prompt: (B, 128) long or float32  →  (B, n_targets) logits"""
        ids = prompt.long().clamp(0, 255)
        tok = self.prompt_embed(ids) + self.prompt_pos_embed
        B   = tok.shape[0]
        cls = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls, tok], dim=1)
        seq = self.backbone_norm(self.backbone(seq + self.backbone_pos_embed))
        ctx = self.context_proj(seq[:, 0, :])
        return self.classifier(ctx)

    def predict(self, prompt: torch.Tensor) -> torch.Tensor:
        """Returns argmax goal_id (B,) long."""
        return self.forward(prompt).argmax(dim=-1)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _init_weights(self):
        for p in (self.cls_token, self.backbone_pos_embed, self.prompt_pos_embed):
            nn.init.trunc_normal_(p, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


# ── ComboFEARL ────────────────────────────────────────────────────────────────

class ComboFEARL(nn.Module):
    """Prompt + safety → action, via frozen classifier and frozen MLP.

    The MLP was trained on the full 25-D state vector.  ComboFEARL reconstructs
    that vector analytically from safety20 + the classifier's goal_id prediction,
    then delegates to the frozen MLP.  No training required after both sub-modules
    are loaded.
    """

    MAP_HALF_X: float = 2.5
    MAP_HALF_Y: float = 1.8
    N_TARGETS:  int   = 3

    def __init__(self, classifier: PromptGoalClassifier, mlp: nn.Module):
        super().__init__()
        self.classifier = classifier
        self.mlp        = mlp
        for p in self.parameters():
            p.requires_grad = False

        hx, hy = self.MAP_HALF_X, self.MAP_HALF_Y
        self._max_dist = math.sqrt((2 * hx) ** 2 + (2 * hy) ** 2)

    # ── Public API ────────────────────────────────────────────────────────────

    def forward(self, observations: dict, deterministic: bool = True):
        """Same return signature as MLP.forward(): (actions, values, log_prob)."""
        prompt = observations["prompt"]   # (B, 128)
        safety = observations["safety"]   # (B, 20)

        goal_id = self.classifier.predict(prompt)          # (B,) long
        state25 = self._reconstruct_state25(safety, goal_id)
        return self.mlp({"state": state25}, deterministic=deterministic)

    @property
    def device(self) -> torch.device:
        return next(self.classifier.parameters()).device

    # ── Internal ──────────────────────────────────────────────────────────────

    def _reconstruct_state25(
        self, safety: torch.Tensor, goal_id: torch.Tensor
    ) -> torch.Tensor:
        """Reconstruct the full 25-D MLP input from safety20 + goal_id.

        safety layout  : [pos_xy(2) | yaw(1) | tgt_norm(6) | lidar(11)]
        state25 layout : [pos_xy(2) | yaw(1) | heading(1) | dist(1)
                          | tgt_norm(6) | one_hot(3) | lidar(11)]
        """
        hx, hy = self.MAP_HALF_X, self.MAP_HALF_Y

        pos_xy = safety[:, 0:2]    # (B, 2) normalised
        yaw_n  = safety[:, 2:3]    # (B, 1) normalised
        tgt_n  = safety[:, 3:9]    # (B, 6) normalised
        lidar  = safety[:, 9:20]   # (B, 11)

        # Denormalise robot pose
        rx      = pos_xy[:, 0] * 2 * hx - hx
        ry      = pos_xy[:, 1] * 2 * hy - hy
        yaw_raw = yaw_n[:, 0]  * 2 * math.pi - math.pi

        # Denormalise all target positions  →  (B, 3, 2)
        tgt_xy = tgt_n.view(-1, self.N_TARGETS, 2)
        tx     = tgt_xy[:, :, 0] * 2 * hx - hx   # (B, 3)
        ty     = tgt_xy[:, :, 1] * 2 * hy - hy   # (B, 3)
        tgt_denorm = torch.stack([tx, ty], dim=-1)  # (B, 3, 2)

        # Select the goal target via goal_id  →  (B, 2)
        idx     = goal_id.view(-1, 1, 1).expand(-1, 1, 2)
        goal_xy = tgt_denorm.gather(1, idx).squeeze(1)

        # Heading angle, normalised to [0, 1]
        gvec_x      = goal_xy[:, 0] - rx
        gvec_y      = goal_xy[:, 1] - ry
        goal_angle  = torch.atan2(gvec_y, gvec_x)
        heading_raw = (goal_angle - yaw_raw + math.pi) % (2 * math.pi) - math.pi
        heading_n   = ((heading_raw + math.pi) / (2 * math.pi)).unsqueeze(1)   # (B, 1)

        # Distance to goal, normalised to [0, 1]
        dist_raw = torch.sqrt(gvec_x ** 2 + gvec_y ** 2 + 1e-8)
        dist_n   = (dist_raw / self._max_dist).clamp(0.0, 1.0).unsqueeze(1)   # (B, 1)

        # One-hot goal encoding
        one_hot = F.one_hot(goal_id, num_classes=self.N_TARGETS).float()       # (B, 3)

        return torch.cat([pos_xy, yaw_n, heading_n, dist_n, tgt_n, one_hot, lidar], dim=1)

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        obs_space,
        act_space,
        device: str | torch.device = "cpu",
    ) -> "ComboFEARL":
        """Load a bundle checkpoint saved by train_prompt_classifier.py."""
        from architecture.mlp_policy import MLP

        bundle = torch.load(checkpoint_path, map_location=device)

        classifier = PromptGoalClassifier(**bundle["classifier_kwargs"])
        classifier.load_state_dict(bundle["classifier"])
        classifier.eval()

        mlp = MLP(
            observation_space=obs_space,
            action_space=act_space,
            hidden_dim=bundle["mlp_hidden_dim"],
        )
        mlp.load_state_dict(bundle["mlp"])
        mlp.eval()

        return cls(classifier, mlp).to(device)
