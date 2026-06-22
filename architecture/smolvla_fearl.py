"""SmolVLAFEARL — SmolVLM2 VLM backbone + safety sensors → PPO actor-critic.

Uses HuggingFaceTB/SmolVLM2-256M-Video-Instruct (the VLM backbone of SmolVLA)
as a language feature extractor with LoRA fine-tuning on the language attention
layers.  The policy takes the same {prompt, safety} observation dict as
MicroFEARLDRL and is fully compatible with train_ppo_microfearl.py via
--policy smolvla.

Architecture (text-only)
-------------------------
1. Decode prompt bytes  (B, 128) float32  →  list of UTF-8 strings
2. Tokenise with SmolVLM2 tokenizer  (per-text cache, no image needed)
3. Forward through language backbone  →  last-token hidden state  (B, vlm_hidden)
4. Project  →  (B, vlm_proj_dim)   [default 16]
5. Concat with safety  (B, 20)  →  action trunk (2-layer MLP)  →  (B, hidden_dim)
6. Action logits  (B, n_actions)   +   value head  (B, 1)

Safety obs layout (20-D):  pos_xy(2) | yaw(1) | all_targets_xy(6) | lidar(11)
All three target positions are always present; the language prompt identifies
which target is active via the VLM text features.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SmolVLAFEARL(nn.Module):
    """SmolVLA-200M backbone + LoRA language fine-tuning + action/value heads."""

    # SmolVLM2-256M is the smallest variant (~256 M params, hidden_size=576).
    # SmolVLM2-500M-Video-Instruct is the exact backbone SmolVLA was built on.
    DEFAULT_MODEL = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"

    def __init__(
        self,
        observation_space=None,
        action_space=None,
        smolvla_model: str = DEFAULT_MODEL,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        hidden_dim: int = 256,
        vlm_proj_dim: int = 16,
        dropout: float = 0.1,
        use_image: bool = False,
        **kwargs,
    ):
        super().__init__()

        if observation_space is None or action_space is None:
            raise ValueError("observation_space and action_space must be provided.")

        self.use_image = use_image

        # Observation / action dims
        if hasattr(observation_space, "spaces"):
            safety_dim = observation_space.spaces["safety"].shape[0]
        else:
            safety_dim = observation_space["safety"].shape[0]
        self.safety_dim = safety_dim
        action_dim = action_space.n if hasattr(action_space, "n") else int(action_space)

        # ── Load backbone ─────────────────────────────────────────────────── #
        print(f"  Loading SmolVLA backbone: {smolvla_model}  (use_image={use_image})")
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(smolvla_model, trust_remote_code=True)
        self.backbone  = AutoModelForImageTextToText.from_pretrained(
            smolvla_model,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        # Freeze everything first
        for param in self.backbone.parameters():
            param.requires_grad_(False)

        # ── LoRA on language attention layers ─────────────────────────────── #
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        )
        self.backbone = get_peft_model(self.backbone, lora_cfg)
        # Required for gradient checkpointing with PEFT: propagates gradients
        # through the frozen embedding layer so checkpointed segments can backprop.
        self.backbone.enable_input_require_grads()
        self.backbone.gradient_checkpointing_enable()
        n_lora = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        print(f"  LoRA trainable params : {n_lora:,}")

        # ── VLM hidden dim + projection ───────────────────────────────────── #
        vlm_hidden = self._read_hidden_size()
        self._vlm_hidden = vlm_hidden
        # Per-env rollout embedding cache (refreshed only at episode boundaries).
        self._vlm_cache: torch.Tensor | None = None
        self.vlm_proj    = nn.Linear(vlm_hidden, vlm_proj_dim)
        self.target_probe = nn.Linear(vlm_proj_dim, 3)   # predicts goal_id 0/1/2
        print(f"  VLM hidden dim        : {vlm_hidden}  →  proj {vlm_proj_dim}")

        # ── Action trunk + heads ─────────────────────────────────────────── #
        self.action_trunk = nn.Sequential(
            nn.Linear(vlm_proj_dim + safety_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.action_logits = nn.Linear(hidden_dim, action_dim)
        self.value_head    = nn.Linear(hidden_dim, 1)

        # Per-text token cache: text → (input_ids 1-D, attention_mask 1-D) on CPU.
        self._token_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        self._init_weights()

    # ── Config helper ─────────────────────────────────────────────────────── #

    def _read_hidden_size(self) -> int:
        cfg = self.backbone.config
        for attr in ("text_config", "language_config"):
            sub = getattr(cfg, attr, None)
            if sub is not None and hasattr(sub, "hidden_size"):
                return sub.hidden_size
        if hasattr(cfg, "hidden_size"):
            return cfg.hidden_size
        # Walk into common sub-model names
        base = self.backbone.base_model.model
        for attr in ("language_model", "model"):
            lm = getattr(base, attr, None)
            if lm is not None and hasattr(getattr(lm, "config", None), "hidden_size"):
                return lm.config.hidden_size
        raise RuntimeError(
            "Cannot determine VLM hidden size from config. "
            "Inspect self.backbone.config and extend _read_hidden_size()."
        )

    # ── Tokenisation ──────────────────────────────────────────────────────── #

    @staticmethod
    def _decode_prompt_bytes(prompt: torch.Tensor) -> list[str]:
        """(B, 128) float32 byte tensor → list of UTF-8 strings."""
        texts: list[str] = []
        for row in prompt.long().clamp(0, 255).cpu().numpy():
            raw  = bytes(int(b) for b in row).rstrip(b"\x00")
            text = raw.decode("utf-8", errors="replace").strip()
            texts.append(text or " ")
        return texts

    def _cached_tokens(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (input_ids, attention_mask) for one text — 1-D, no padding.

        We use the tokenizer directly (no processor images) because SmolVLM's
        processor requires <image> tokens in the text to match any image passed.
        We only need text features, so we skip the vision encoder entirely.
        """
        if text not in self._token_cache:
            enc = self.processor.tokenizer(
                text,
                return_tensors="pt",
                add_special_tokens=True,
            )
            self._token_cache[text] = (
                enc["input_ids"][0].cpu(),
                enc["attention_mask"][0].cpu(),
            )
        return self._token_cache[text]

    def _build_inputs_with_image(
        self, texts: list[str], images_np, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Process text + top-down image using the full SmolVLM2 processor.

        images_np: (B, H, W, 3) uint8 numpy array — one image per text.
        Returns the full processor output (input_ids, attention_mask, pixel_values, ...)
        moved to device.
        """
        import numpy as np
        from PIL import Image as PILImage

        # SmolVLM processor requires images as a nested list:
        # one inner list per text entry, each containing the PIL images for that text.
        pil_images = [[PILImage.fromarray(img)] for img in images_np]
        formatted  = [f"<image>\n{t}" for t in texts]
        enc = self.processor(
            text=formatted,
            images=pil_images,
            return_tensors="pt",
            padding=True,
        )
        return {k: v.to(device) for k, v in enc.items()}

    def _build_inputs(self, texts: list[str], device: torch.device) -> dict[str, torch.Tensor]:
        """Left-pad a tokenised batch (text-only, no pixel_values)."""
        per_text = [self._cached_tokens(t) for t in texts]
        B        = len(texts)
        max_len  = max(ids.shape[0] for ids, _ in per_text)

        # Left-padding (align real tokens to the right — standard for causal LMs)
        input_ids      = torch.zeros(B, max_len, dtype=torch.long)
        attention_mask = torch.zeros(B, max_len, dtype=torch.long)
        for i, (ids, mask) in enumerate(per_text):
            L = ids.shape[0]
            input_ids     [i, max_len - L:] = ids
            attention_mask[i, max_len - L:] = mask

        return {
            "input_ids":      input_ids.to(device),
            "attention_mask": attention_mask.to(device),
        }

    # ── Hidden state extraction ───────────────────────────────────────────── #

    @staticmethod
    def _last_token_hidden(outputs, attention_mask: torch.Tensor) -> torch.Tensor:
        """Last non-padding token hidden state, shape (B, H)."""
        if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            hs = outputs.last_hidden_state
        elif hasattr(outputs, "hidden_states") and outputs.hidden_states:
            hs = outputs.hidden_states[-1]
        elif (
            hasattr(outputs, "encoder_last_hidden_state")
            and outputs.encoder_last_hidden_state is not None
        ):
            # Encoder-decoder models: use encoder side
            hs = outputs.encoder_last_hidden_state
        else:
            raise RuntimeError(
                "SmolVLA output exposes no hidden states. "
                "Verify that output_hidden_states=True is honoured by the model. "
                "You may need to call self.backbone.base_model.model.language_model directly."
            )
        B, S, H = hs.shape
        lengths  = attention_mask.sum(dim=1).long() - 1
        lengths  = lengths.clamp(0, S - 1)
        idx      = lengths[:, None, None].expand(B, 1, H)
        return hs.gather(1, idx).squeeze(1)   # (B, H)

    # ── Core trunk ────────────────────────────────────────────────────────── #

    def _encode_prompts(
        self, prompt: torch.Tensor, image: torch.Tensor | None = None
    ) -> torch.Tensor:
        """(B, 128) byte tensor → (B, vlm_hidden) VLM feature.

        When use_image=True and image is provided, runs the full vision+language
        forward pass. Otherwise tokenises text only (faster, cached).
        """
        import numpy as np

        device = self.device
        texts  = self._decode_prompt_bytes(prompt)
        if self.use_image and image is not None:
            images_np = image.cpu().numpy().astype(np.uint8)
            inputs = self._build_inputs_with_image(texts, images_np, device)
        else:
            inputs = self._build_inputs(texts, device)
        outputs = self.backbone(**inputs, output_hidden_states=True, return_dict=True)
        return self._last_token_hidden(outputs, inputs["attention_mask"])

    def _trunk(self, observations: dict,
               rollout_done: torch.Tensor | None = None) -> torch.Tensor:
        prompt = observations["prompt"]                   # (B, 128)
        safety = observations["safety"].to(self.device)   # (B, 20) fp32
        image  = observations.get("image") if self.use_image else None

        if rollout_done is not None and not self.training:
            # Cached rollout mode: only re-encode envs starting a new episode.
            # This avoids running the full VLM at every env step — typically 50-200×
            # fewer forward passes per rollout, making rollout collection nearly free.
            B = prompt.shape[0]
            if self._vlm_cache is None or self._vlm_cache.shape[0] != B:
                self._vlm_cache = torch.zeros(B, self._vlm_hidden, device=self.device)
                rollout_done = torch.ones(B, dtype=torch.bool)
            refresh = rollout_done.to(device=self.device)
            if refresh.any():
                idx_cuda = refresh.nonzero(as_tuple=True)[0]
                idx_cpu  = idx_cuda.cpu()
                sub_img  = image[idx_cpu] if image is not None else None
                self._vlm_cache[idx_cuda] = self._encode_prompts(prompt[idx_cuda], sub_img).float().detach()
            vlm = self._vlm_cache
        else:
            vlm = self._encode_prompts(prompt, image).float()  # bf16→fp32

        vlm_proj = self.vlm_proj(vlm.float())
        return self.action_trunk(torch.cat([vlm_proj, safety], dim=1))

    # ── DAgger API ───────────────────────────────────────────────────────── #

    def encode_proj(self, observations: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """VLM → projection, used during DAgger gradient steps.

        Returns (vlm_proj, safety) — (B, vlm_proj_dim), (B, safety_dim).
        Always runs the full VLM (no cache) so gradients flow through LoRA.
        """
        prompt = observations["prompt"]
        safety = observations["safety"].to(self.device)
        image  = observations.get("image") if self.use_image else None
        vlm      = self._encode_prompts(prompt, image).float()
        vlm_proj = self.vlm_proj(vlm)
        return vlm_proj, safety

    # ── PPO API ───────────────────────────────────────────────────────────── #

    def forward(self, observations: dict, deterministic: bool = False,
                rollout_done: torch.Tensor | None = None):
        """Return (action, value, log_prob).

        rollout_done: (B,) bool — True for envs that just started a new episode.
        When provided, the VLM embedding is read from cache and refreshed only for
        those envs. Pass None (default) during the PPO update so evaluate_actions
        always recomputes from scratch with full gradients.
        """
        hidden  = self._trunk(observations, rollout_done=rollout_done)
        logits  = self.action_logits(hidden)
        value   = self.value_head(hidden)
        dist    = torch.distributions.Categorical(logits=logits)
        actions = torch.argmax(logits, dim=1) if deterministic else dist.sample()
        return actions, value, dist.log_prob(actions)

    def evaluate_actions(self, observations: dict, actions: torch.Tensor):
        """Return (value, log_prob, entropy) — called inside the PPO update."""
        hidden = self._trunk(observations)
        logits = self.action_logits(hidden)
        value  = self.value_head(hidden)
        dist   = torch.distributions.Categorical(logits=logits)
        return value, dist.log_prob(actions.to(logits.device)), dist.entropy()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear) and m.weight.requires_grad:
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
