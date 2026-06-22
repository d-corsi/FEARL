"""MicroFEARL — prompt-only policy with two auxiliary probes.

Architecture
------------
1. Byte-level prompt encoder
   Embedding(256, lang_embed_dim) + positional → (B, 128, lang_embed_dim)

2. Backbone Transformer  [CLS | 128 prompt tokens]
   backbone_depth × TransformerEncoderLayer (pre-norm, GELU) → CLS projected to context_dim

   Kept small (lang_embed_dim=32, depth=2) because the backbone's only job is to classify
   which of 3 targets the prompt describes — it does not need to parse complex language.

3. Probe 1 — target-class probe  [training only]
   Linear(context_dim, n_targets) → CrossEntropy loss
   Forces the context to encode goal identity from the prompt alone.

4. Action trunk  [context (8D) | safety (20D)] → hidden_dim
   2-layer MLP with Tanh + Dropout.
   safety = [pos_xy(2), yaw(1), targets_xy(6), lidar(11)]  — heading deliberately excluded.

5. Probe 2 — state reconstruction probe  [training only]
   Linear(hidden_dim, full_state_dim) → MSE loss
   Forces the trunk's hidden representation to encode heading and distance, which are
   derivable from pos_xy + targets_xy + yaw but not explicitly provided in safety.

6. Action logits  hidden → Discrete(n_actions)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MicroFEARL(nn.Module):
    """Prompt-only policy: no image encoder; safety sensor drives navigation.

    Parameters
    ----------
    observation_space, action_space : gymnasium spaces (required)
    lang_embed_dim  : token dimensionality in the prompt encoder and backbone
    backbone_depth  : number of backbone TransformerEncoder layers
    backbone_heads  : number of attention heads (must divide lang_embed_dim)
    context_dim     : size of the projected CLS vector fed to trunk and Probe 1
    hidden_dim      : hidden size of the action trunk MLP
    n_targets       : number of goal classes (Probe 1 output, default 3)
    full_state_dim  : full state vector size for Probe 2 MSE (default 25)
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
        n_targets: int = 3,
        full_state_dim: int = 25,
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
        self.observation_space = observation_space
        self.action_space = action_space
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.prompt_max_len = 128

        if hasattr(observation_space, "spaces"):
            safety_dim = observation_space.spaces["safety"].shape[0]
        else:
            safety_dim = observation_space["safety_observation_shape"][0]
        self.safety_dim = safety_dim

        if hasattr(action_space, "n"):
            action_dim = action_space.n
        else:
            action_dim = int(action_space)

        # ------------------------------------------------------------------ #
        # 1. Byte-level prompt encoder
        # ------------------------------------------------------------------ #
        self.prompt_embed = nn.Embedding(256, lang_embed_dim)
        self.prompt_pos_embed = nn.Parameter(
            torch.zeros(1, self.prompt_max_len, lang_embed_dim)
        )

        # ------------------------------------------------------------------ #
        # 2. Backbone Transformer  [CLS | p_0 … p_127]  length = 129
        # ------------------------------------------------------------------ #
        seq_len = 1 + self.prompt_max_len
        self.cls_token = nn.Parameter(torch.zeros(1, 1, lang_embed_dim))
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
        self.context_proj = nn.Sequential(
            nn.Linear(lang_embed_dim, context_dim),
            nn.Dropout(dropout),
        )

        # ------------------------------------------------------------------ #
        # 3. Probe 1 — target class  (CE, training only)
        # ------------------------------------------------------------------ #
        self.target_probe = nn.Linear(context_dim, n_targets)

        # ------------------------------------------------------------------ #
        # 4. Action trunk  [context | safety] → hidden_dim
        # ------------------------------------------------------------------ #
        action_in = context_dim + safety_dim
        self.action_trunk = nn.Sequential(
            nn.Linear(action_in, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )

        # ------------------------------------------------------------------ #
        # 5. Probe 2 — full state reconstruction  (MSE, training only)
        # ------------------------------------------------------------------ #
        self.state_probe = nn.Linear(hidden_dim, full_state_dim)

        # ------------------------------------------------------------------ #
        # 6. Action logits  hidden → action_dim
        # ------------------------------------------------------------------ #
        self.action_logits = nn.Linear(hidden_dim, action_dim)

        self._init_weights()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def forward(self, observations: dict, deterministic: bool = False):
        context, safety = self.encode_context(observations)
        hidden = self.action_trunk(torch.cat([context, safety], dim=1))
        logits = self.action_logits(hidden)
        dist = torch.distributions.Categorical(logits=logits)
        actions = torch.argmax(logits, dim=1) if deterministic else dist.sample()
        return actions, dist.log_prob(actions)

    def evaluate_actions(self, observations: dict, actions: torch.Tensor):
        context, safety = self.encode_context(observations)
        hidden = self.action_trunk(torch.cat([context, safety], dim=1))
        logits = self.action_logits(hidden)
        dist = torch.distributions.Categorical(logits=logits)
        actions = actions.to(logits.device)
        return dist.log_prob(actions), dist.entropy()

    def encode_context(
        self, observations: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the prompt through the backbone.

        Returns
        -------
        context : (B, context_dim)  — projected CLS token encoding goal identity
        safety  : (B, safety_dim)   — safety sensor, passed through unchanged
        """
        prompt = observations["prompt"]  # (B, 128)
        safety = observations["safety"]  # (B, safety_dim)

        prompt_tokens = self._encode_prompt(prompt)
        B = prompt_tokens.shape[0]
        cls = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls, prompt_tokens], dim=1)
        seq = self.backbone_norm(self.backbone(seq + self.backbone_pos_embed))
        context = self.context_proj(seq[:, 0, :])
        return context, safety

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _encode_prompt(self, prompt: torch.Tensor) -> torch.Tensor:
        ids = prompt.long().clamp(0, 255)
        return self.prompt_embed(ids) + self.prompt_pos_embed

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
