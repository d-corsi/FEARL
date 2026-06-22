"""MicroFEARL-DRL — prompt + safety policy for direct reinforcement learning.

Identical to MicroFEARL in its encoder / trunk design but:
  - No auxiliary probes (target-class or state-reconstruction).
  - Adds a value head on top of the shared trunk for actor-critic (PPO).

Input at every step
-------------------
  prompt : (B, 128)  — UTF-8 byte sequence, zero-padded
  safety : (B, 20)   — [pos_xy(2), yaw(1), targets_xy(6), lidar(11)]
                       heading and distance deliberately excluded

Architecture
------------
1. Byte-level prompt encoder  →  (B, 128, lang_embed_dim)
2. Backbone Transformer [CLS | prompt tokens]  →  context  (B, context_dim)
3. Action trunk  [context | safety]  →  hidden  (B, hidden_dim)
4. Action head   hidden  →  Categorical logits  (B, n_actions)
5. Value head    hidden  →  scalar               (B, 1)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MicroFEARLDRL(nn.Module):
    """Prompt + safety actor-critic for PPO.  No probes.

    Parameters
    ----------
    observation_space, action_space : gymnasium spaces (required)
    lang_embed_dim  : token dimensionality in the prompt encoder / backbone
    backbone_depth  : number of TransformerEncoder layers
    backbone_heads  : number of attention heads (must divide lang_embed_dim)
    context_dim     : size of the projected CLS vector fed to the trunk
    hidden_dim      : hidden size of the action trunk MLP
    dropout         : dropout probability throughout
    seed            : optional RNG seed
    """

    def __init__(
        self,
        observation_space=None,
        action_space=None,
        lang_embed_dim: int = 32,
        backbone_depth: int = 2,
        backbone_heads: int = 2,
        context_dim: int = 8,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        seed: int | None = None,
        **kwargs,
    ):
        super().__init__()
        del kwargs

        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        if observation_space is None or action_space is None:
            raise ValueError("observation_space and action_space must be provided.")

        self.context_dim  = context_dim
        self.hidden_dim   = hidden_dim
        self.prompt_max_len = 128

        if hasattr(observation_space, "spaces"):
            safety_dim = observation_space.spaces["safety"].shape[0]
        else:
            safety_dim = observation_space["safety_observation_shape"][0]
        self.safety_dim = safety_dim

        action_dim = action_space.n if hasattr(action_space, "n") else int(action_space)

        # ── 1. Byte-level prompt encoder ──────────────────────────────────── #
        self.prompt_embed     = nn.Embedding(256, lang_embed_dim)
        self.prompt_pos_embed = nn.Parameter(
            torch.zeros(1, self.prompt_max_len, lang_embed_dim)
        )

        # ── 2. Backbone Transformer  [CLS | p_0 … p_127] ─────────────────── #
        seq_len = 1 + self.prompt_max_len
        self.cls_token        = nn.Parameter(torch.zeros(1, 1, lang_embed_dim))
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

        # ── 3. Action trunk  [context | safety] → hidden ─────────────────── #
        trunk_in = context_dim + safety_dim
        self.action_trunk = nn.Sequential(
            nn.Linear(trunk_in, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )

        # ── 4. Action head ────────────────────────────────────────────────── #
        self.action_logits = nn.Linear(hidden_dim, action_dim)

        # ── 5. Value head ─────────────────────────────────────────────────── #
        self.value_head = nn.Linear(hidden_dim, 1)

        self._init_weights()

    # ── Public API (matches MLP signature expected by train_ppo) ─────────── #

    def forward(self, observations: dict, deterministic: bool = False):
        """Return (action, value, log_prob)."""
        hidden = self._trunk(observations)
        logits = self.action_logits(hidden)
        value  = self.value_head(hidden)
        dist   = torch.distributions.Categorical(logits=logits)
        actions = torch.argmax(logits, dim=1) if deterministic else dist.sample()
        return actions, value, dist.log_prob(actions)

    def evaluate_actions(self, observations: dict, actions: torch.Tensor):
        """Return (value, log_prob, entropy) — used in the PPO update."""
        hidden = self._trunk(observations)
        logits = self.action_logits(hidden)
        value  = self.value_head(hidden)
        dist   = torch.distributions.Categorical(logits=logits)
        actions = actions.to(logits.device)
        return value, dist.log_prob(actions), dist.entropy()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    # ── Internal helpers ──────────────────────────────────────────────────── #

    def _trunk(self, observations: dict) -> torch.Tensor:
        """Encode prompt + safety, run through the action trunk."""
        prompt = observations["prompt"]  # (B, 128)
        safety = observations["safety"].to(self.device)  # (B, safety_dim)

        ids = prompt.long().clamp(0, 255).to(self.device)
        prompt_tokens = self.prompt_embed(ids) + self.prompt_pos_embed

        B = prompt_tokens.shape[0]
        cls = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls, prompt_tokens], dim=1)
        seq = self.backbone_norm(self.backbone(seq + self.backbone_pos_embed))
        context = self.context_proj(seq[:, 0, :])  # (B, context_dim)

        return self.action_trunk(torch.cat([context, safety], dim=1))

    def _init_weights(self):
        for p in (self.cls_token, self.backbone_pos_embed, self.prompt_pos_embed):
            nn.init.trunc_normal_(p, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight, std=0.02)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
