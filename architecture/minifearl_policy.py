"""MiniFEARL — lightweight vision-language policy trained entirely from scratch.

Architecture overview
---------------------
1. Mini ViT
   - Patch embedding (Conv2d) + learned positional embedding
   - N x TransformerEncoderLayer (pre-norm, bidirectional, dropout)
   - Output: all 196 patch tokens  →  (B, num_patches, vit_embed_dim)

2. Visual projector (shared linear MLP)
   - Maps each patch token into the backbone embedding space
   - Output: 196 image tokens  →  (B, num_patches, lang_embed_dim)

3. Byte-level prompt encoder
   - nn.Embedding(256, lang_embed_dim) over the raw UTF-8 byte sequence
   - + learned positional embedding
   - Output: (B, prompt_max_len, lang_embed_dim)

4. Backbone Transformer
   - Sequence: [global CLS | 196 image tokens | prompt tokens]   length = 325
   - M x TransformerEncoderLayer (pre-norm, full self-attention, no causal mask)
   - Output: global [CLS] token  →  (B, lang_embed_dim)

5. Context projection
   - Linear(lang_embed_dim, context_dim=128) + Dropout
   - Output: context embedding  →  (B, context_dim)

6. State probe  [training only]
   - Small MLP: context_dim → context_dim → probe_dim (default 14)
   - Predicts the full 14D state vector from the context.
   - Provides an auxiliary MSE supervision signal during imitation learning.
   - Forces the context to encode goal-relevant spatial info without leaking
     the raw state to the action head — unused at evaluation time.

7. Action head
   - Input: [context | safety]  →  (B, context_dim + safety_dim)
   - 3-layer MLP with Dropout  →  discrete action logits
   - Deliberately does NOT see the raw state: all navigation information
     must be extracted from image + safety + prompt by the backbone.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    """Split an image into non-overlapping patches and linearly project each one."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 128,
    ):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)  →  (B, num_patches, embed_dim)
        return self.proj(x).flatten(2).transpose(1, 2)


class MiniFEARL(nn.Module):
    """Lightweight vision-language policy trained entirely from scratch.

    Parameters
    ----------
    observation_space, action_space : gymnasium spaces (required)
    img_size        : input image resolution (height == width)
    patch_size      : ViT patch size in pixels
    vit_embed_dim   : token dimensionality inside the ViT
    vit_depth       : number of ViT Transformer layers
    vit_heads       : number of attention heads in the ViT
    lang_embed_dim  : token dimensionality in the backbone (and prompt encoder)
    backbone_depth  : number of backbone Transformer layers
    backbone_heads  : number of attention heads in the backbone
    context_dim     : size of the projected context vector fed to the action head
    hidden_dim      : hidden size of the action head MLP
    probe_dim       : output size of the state probe (default 14 = full state vector)
    dropout         : dropout probability used in transformers and the action head
    seed            : optional RNG seed for reproducibility
    """

    def __init__(
        self,
        observation_space=None,
        action_space=None,
        img_size: int = 224,
        patch_size: int = 16,
        vit_embed_dim: int = 128,
        vit_depth: int = 4,
        vit_heads: int = 4,
        lang_embed_dim: int = 128,
        backbone_depth: int = 4,
        backbone_heads: int = 4,
        context_dim: int = 128,
        hidden_dim: int = 64,
        probe_dim: int = 14,
        dropout: float = 0.1,
        seed: int | None = None,
        **kwargs,
    ):
        super().__init__()
        del kwargs  # absorb unused keyword arguments for API compatibility

        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        if observation_space is None or action_space is None:
            raise ValueError("observation_space and action_space must be provided.")
        self.observation_space = observation_space
        self.action_space = action_space
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.prompt_max_len = 128  # fixed by the environment encoding

        # --- Derive dims from spaces ---
        if hasattr(observation_space, "spaces"):
            safety_dim = observation_space.spaces["safety"].shape[0]
            state_dim  = observation_space.spaces["state"].shape[0]
        else:
            safety_dim = observation_space["safety_observation_shape"][0]
            state_dim  = observation_space["vector_observation_shape"][0]

        self.safety_dim = safety_dim
        self.state_dim  = state_dim

        if hasattr(action_space, "n"):
            action_dim = action_space.n
        else:
            action_dim = int(action_space)

        # --- Image normalisation buffers (ImageNet stats, never trained) ---
        self.register_buffer(
            "pixel_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

        # ------------------------------------------------------------------ #
        # 1. Mini ViT
        # ------------------------------------------------------------------ #
        num_patches = (img_size // patch_size) ** 2
        self.num_patches = num_patches
        self.patch_embed = PatchEmbed(img_size, patch_size, 3, vit_embed_dim)
        self.vit_cls_token = nn.Parameter(torch.zeros(1, 1, vit_embed_dim))
        self.vit_pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, vit_embed_dim)
        )
        self.vit_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=vit_embed_dim,
                nhead=vit_heads,
                dim_feedforward=vit_embed_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,  # pre-norm for training stability
            ),
            num_layers=vit_depth,
            enable_nested_tensor=False,
        )
        self.vit_norm = nn.LayerNorm(vit_embed_dim)

        # ------------------------------------------------------------------ #
        # 2. Visual projector  (ViT [CLS] token  →  backbone space)
        # ------------------------------------------------------------------ #
        self.visual_projector = nn.Sequential(
            nn.Linear(vit_embed_dim, lang_embed_dim),
            nn.GELU(),
            nn.Linear(lang_embed_dim, lang_embed_dim),
        )

        # ------------------------------------------------------------------ #
        # 3. Byte-level prompt encoder
        # ------------------------------------------------------------------ #
        self.prompt_embed = nn.Embedding(256, lang_embed_dim)
        self.prompt_pos_embed = nn.Parameter(
            torch.zeros(1, self.prompt_max_len, lang_embed_dim)
        )

        # ------------------------------------------------------------------ #
        # 4. Backbone Transformer
        #    Sequence: [global CLS | 196 img tokens | p_0 … p_127]  length = 325
        # ------------------------------------------------------------------ #
        seq_len = 1 + num_patches + self.prompt_max_len  # 325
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

        # ------------------------------------------------------------------ #
        # 5. Context projection  (backbone CLS  →  context_dim)
        # ------------------------------------------------------------------ #
        self.context_proj = nn.Sequential(
            nn.Linear(lang_embed_dim, context_dim),
            nn.Dropout(dropout),
        )

        # ------------------------------------------------------------------ #
        # 6. State probe  (context  →  probe prediction)  [training only]
        # Predicts [agent_pos(2), goal_pos(2), goal_dir(2)] — 6D by default.
        # ------------------------------------------------------------------ #
        self.state_probe = nn.Sequential(
            nn.Linear(context_dim, context_dim),
            nn.Tanh(),
            nn.Linear(context_dim, probe_dim),
        )

        # ------------------------------------------------------------------ #
        # 7. Action head  ([context | safety]  →  action logits)
        #
        # Deliberately does NOT receive the raw state vector — all spatial
        # information must be extracted from image/prompt/safety by the
        # backbone (encouraged by the state probe auxiliary loss).
        # ------------------------------------------------------------------ #
        action_in = context_dim + safety_dim
        self.action_head = nn.Sequential(
            nn.Linear(action_in, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, action_dim),
        )

        self._init_weights()
        # self._log_trainable_parameters()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def forward(self, observations: dict, deterministic: bool = False):
        """Return (actions, log_prob)."""
        context, safety = self.encode_context(observations)
        logits = self.action_head(torch.cat([context, safety], dim=1))
        dist = torch.distributions.Categorical(logits=logits)
        actions = torch.argmax(logits, dim=1) if deterministic else dist.sample()
        return actions, dist.log_prob(actions)

    def evaluate_actions(self, observations: dict, actions: torch.Tensor):
        """Return (log_prob, entropy) for a given batch of actions."""
        context, safety = self.encode_context(observations)
        logits = self.action_head(torch.cat([context, safety], dim=1))
        dist = torch.distributions.Categorical(logits=logits)
        actions = actions.to(logits.device)
        return dist.log_prob(actions), dist.entropy()

    def encode_context(
        self, observations: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the full visual + backbone pipeline.

        Returns
        -------
        context : (B, context_dim)  — projected backbone [CLS] token
        safety  : (B, safety_dim)   — safety sensor, passed through unchanged

        Note: state is intentionally NOT returned here — it is privileged
        teacher information used only by the probe during training.
        """
        image  = observations["image"]   # (B, H, W, C) uint8 as float32
        prompt = observations["prompt"]  # (B, 128)
        safety = observations["safety"]  # (B, safety_dim)

        # 1+2. ViT encode → project all patch tokens to backbone space
        img_tokens = self._encode_image(image)  # (B, num_patches, lang_embed_dim)

        # 3. Byte prompt encode
        prompt_tokens = self._encode_prompt(prompt)  # (B, 128, lang_embed_dim)

        # 4. Backbone: [CLS | img_tokens | prompt_tokens]
        B = img_tokens.shape[0]
        cls = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls, img_tokens, prompt_tokens], dim=1)
        seq = self.backbone_norm(self.backbone(seq + self.backbone_pos_embed))

        # 5. Context projection on global CLS output
        context = self.context_proj(seq[:, 0, :])  # (B, context_dim)

        return context, safety

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """(B, H, W, C) float32 (0-255) → (B, num_patches, lang_embed_dim) via ViT + projector."""
        x = image.permute(0, 3, 1, 2).float().div(255.0)
        x = (x - self.pixel_mean) / self.pixel_std

        patches = self.patch_embed(x)
        B = patches.shape[0]
        cls = self.vit_cls_token.expand(B, -1, -1)
        x = self.vit_norm(self.vit_encoder(torch.cat([cls, patches], dim=1) + self.vit_pos_embed))

        # Drop the ViT CLS token; project all 196 patch tokens to backbone space
        return self.visual_projector(x[:, 1:, :])

    def _encode_prompt(self, prompt: torch.Tensor) -> torch.Tensor:
        """(B, 128) float32/uint8 → (B, 128, lang_embed_dim)."""
        ids = prompt.long().clamp(0, 255)
        return self.prompt_embed(ids) + self.prompt_pos_embed

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #

    def _init_weights(self):
        for p in (
            self.vit_cls_token,
            self.vit_pos_embed,
            self.cls_token,
            self.backbone_pos_embed,
            self.prompt_pos_embed,
        ):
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

    def _log_trainable_parameters(self):
        def count(*modules):
            return sum(
                p.numel() for m in modules for p in m.parameters() if p.requires_grad
            )

        vit_params      = count(self.patch_embed, self.vit_encoder, self.vit_norm)
        proj_params     = count(self.visual_projector)
        prompt_params   = count(self.prompt_embed)
        backbone_params = count(self.backbone, self.backbone_norm)
        ctx_params      = count(self.context_proj)
        probe_params    = count(self.state_probe)
        head_params     = count(self.action_head)
        embed_params    = sum(
            p.numel()
            for p in (
                self.vit_cls_token, self.vit_pos_embed,
                self.cls_token, self.backbone_pos_embed, self.prompt_pos_embed,
            )
        )
        total = (
            vit_params + proj_params + prompt_params + backbone_params
            + ctx_params + probe_params + head_params + embed_params
        )
        print(
            "[MiniFEARL] Trainable params → "
            f"vit: {vit_params:,}, "
            f"visual_proj: {proj_params:,}, "
            f"prompt_enc: {prompt_params:,}, "
            f"backbone: {backbone_params:,}, "
            f"context_proj: {ctx_params:,}, "
            f"state_probe: {probe_params:,}, "
            f"action_head: {head_params:,}, "
            f"pos_embeds+cls: {embed_params:,}, "
            f"total: {total:,}"
        )
