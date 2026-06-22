"""SmolVLACombo — SmolVLA goal-ID classifier + frozen ComboFEARL MLP navigator.

Ablation architecture for the paper:
  - Language backbone : SmolVLM2 (frozen + LoRA) → target_probe → goal_id
  - Navigation        : ComboFEARL action_head (frozen, expert-level)

Pipeline:
    prompt → SmolVLA VLM → vlm_proj (16D) → target_probe → goal_id (argmax)
    goal_id + safety (20D) → _reconstruct_state25 → ComboFEARL action_head → action

The VLM rollout cache is active: the VLM runs once per episode (at reset),
not at every step.

Load via SmolVLACombo.from_checkpoints(smolvla_ckpt, combofearl_ckpt, ...).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from architecture.smolvla_fearl import SmolVLAFEARL


class SmolVLACombo(nn.Module):
    MAP_HALF_X = 2.5
    MAP_HALF_Y = 1.8
    N_TARGETS  = 3

    def __init__(self, smolvla: SmolVLAFEARL, action_head: nn.Module):
        super().__init__()
        self.smolvla     = smolvla
        self.action_head = action_head
        self._max_dist   = math.sqrt((2 * self.MAP_HALF_X) ** 2 + (2 * self.MAP_HALF_Y) ** 2)
        for p in self.smolvla.parameters():
            p.requires_grad_(False)
        for p in self.action_head.parameters():
            p.requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return next(self.smolvla.parameters()).device

    # ── Goal-ID prediction ────────────────────────────────────────────────────

    def _get_goal_id(self, observations: dict, rollout_done=None) -> torch.Tensor:
        """SmolVLA (with cache) → target_probe → goal_id  (B,) long."""
        prompt = observations["prompt"]
        image  = observations.get("image") if self.smolvla.use_image else None
        B      = prompt.shape[0]

        if rollout_done is not None and not self.training:
            # Mirror the rollout cache logic in SmolVLAFEARL._trunk()
            if self.smolvla._vlm_cache is None or self.smolvla._vlm_cache.shape[0] != B:
                self.smolvla._vlm_cache = torch.zeros(
                    B, self.smolvla._vlm_hidden, device=self.device
                )
                rollout_done = torch.ones(B, dtype=torch.bool)
            refresh = rollout_done.to(self.device)
            if refresh.any():
                idx_cuda = refresh.nonzero(as_tuple=True)[0]
                idx_cpu  = idx_cuda.cpu()
                sub_img  = image[idx_cpu] if image is not None else None
                self.smolvla._vlm_cache[idx_cuda] = (
                    self.smolvla._encode_prompts(prompt[idx_cuda], sub_img).float().detach()
                )
            vlm = self.smolvla._vlm_cache
        else:
            vlm = self.smolvla._encode_prompts(prompt, image).float()

        vlm_proj = self.smolvla.vlm_proj(vlm)                          # (B, proj_dim)
        return self.smolvla.target_probe(vlm_proj).argmax(dim=-1)      # (B,) long

    # ── State reconstruction ──────────────────────────────────────────────────

    def _reconstruct_state25(
        self, safety: torch.Tensor, goal_id: torch.Tensor
    ) -> torch.Tensor:
        """safety (B,20) + goal_id (B,) → state25 (B,25).  Mirrors ComboFEARL exactly."""
        hx, hy = self.MAP_HALF_X, self.MAP_HALF_Y

        pos_xy = safety[:, 0:2]
        yaw_n  = safety[:, 2:3]
        tgt_n  = safety[:, 3:9]
        lidar  = safety[:, 9:20]

        rx      = pos_xy[:, 0] * 2 * hx - hx
        ry      = pos_xy[:, 1] * 2 * hy - hy
        yaw_raw = yaw_n[:, 0] * 2 * math.pi - math.pi

        tgt_xy     = tgt_n.view(-1, self.N_TARGETS, 2)
        tx         = tgt_xy[:, :, 0] * 2 * hx - hx
        ty         = tgt_xy[:, :, 1] * 2 * hy - hy
        tgt_denorm = torch.stack([tx, ty], dim=-1)

        idx     = goal_id.view(-1, 1, 1).expand(-1, 1, 2)
        goal_xy = tgt_denorm.gather(1, idx).squeeze(1)

        gvec_x      = goal_xy[:, 0] - rx
        gvec_y      = goal_xy[:, 1] - ry
        goal_angle  = torch.atan2(gvec_y, gvec_x)
        heading_raw = (goal_angle - yaw_raw + math.pi) % (2 * math.pi) - math.pi
        heading_n   = ((heading_raw + math.pi) / (2 * math.pi)).unsqueeze(1)

        dist_raw = torch.sqrt(gvec_x ** 2 + gvec_y ** 2 + 1e-8)
        dist_n   = (dist_raw / self._max_dist).clamp(0.0, 1.0).unsqueeze(1)

        one_hot = F.one_hot(goal_id, num_classes=self.N_TARGETS).float()
        return torch.cat([pos_xy, yaw_n, heading_n, dist_n, tgt_n, one_hot, lidar], dim=1)

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        observations: dict,
        deterministic: bool = True,
        rollout_done=None,
    ):
        safety  = observations["safety"].to(self.device)
        goal_id = self._get_goal_id(observations, rollout_done)    # (B,) long
        state25 = self._reconstruct_state25(safety, goal_id)       # (B, 25)
        logits  = self.action_head(state25)                        # (B, n_actions)

        dist    = torch.distributions.Categorical(logits=logits)
        actions = logits.argmax(1) if deterministic else dist.sample()
        value   = torch.zeros(actions.shape[0], 1, device=self.device)
        return actions, value, dist.log_prob(actions)

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        obs_space,
        act_space,
        device: str | torch.device = "cpu",
    ) -> "SmolVLACombo":
        """Load from a single bundled checkpoint saved by bundle_smolvla_combo.py."""
        bundle = torch.load(ckpt_path, map_location="cpu")
        smolvla_model = bundle.get("smolvla_model", "HuggingFaceTB/SmolVLM2-256M-Video-Instruct")
        vlm_proj_dim  = bundle.get("vlm_proj_dim", 16)

        smolvla = SmolVLAFEARL(
            observation_space=obs_space,
            action_space=act_space,
            smolvla_model=smolvla_model,
            vlm_proj_dim=vlm_proj_dim,
        )
        missing, _ = smolvla.load_state_dict(bundle["smolvla"], strict=False)
        print(f"  SmolVLA  : {len(bundle['smolvla'])} keys loaded  ({len(missing)} missing — frozen backbone expected)")
        smolvla.eval()

        action_head = _build_action_head(bundle["action_head"])
        action_head.eval()
        n = sum(p.numel() for p in action_head.parameters())
        print(f"  ComboFEARL action_head: {n:,} params (frozen)")

        return cls(smolvla, action_head).to(device)

    @classmethod
    def from_checkpoints(
        cls,
        smolvla_ckpt: str,
        combofearl_ckpt: str,
        obs_space,
        act_space,
        smolvla_model: str = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
        vlm_proj_dim: int = 16,
        hidden_dim: int = 256,
        device: str | torch.device = "cpu",
    ) -> "SmolVLACombo":
        """Build from a SmolVLA checkpoint + a ComboFEARL bundle."""
        smolvla = SmolVLAFEARL(
            observation_space=obs_space,
            action_space=act_space,
            smolvla_model=smolvla_model,
            vlm_proj_dim=vlm_proj_dim,
            hidden_dim=hidden_dim,
        )
        ckpt = torch.load(smolvla_ckpt, map_location="cpu")
        missing, _ = smolvla.load_state_dict(ckpt, strict=False)
        print(f"  SmolVLA  : {len(ckpt)} keys loaded  ({len(missing)} missing — frozen backbone expected)")
        smolvla.eval()

        bundle    = torch.load(combofearl_ckpt, map_location="cpu")
        mlp_state = bundle["mlp"]
        head_sd   = {
            k[len("action_head."):]: v
            for k, v in mlp_state.items()
            if k.startswith("action_head.")
        }
        action_head = _build_action_head(head_sd)
        action_head.eval()
        n = sum(p.numel() for p in action_head.parameters())
        print(f"  ComboFEARL action_head: {n:,} params (frozen)")

        return cls(smolvla, action_head).to(device)


# ── Internal helper ───────────────────────────────────────────────────────────

def _build_action_head(state_dict: dict) -> nn.Sequential:
    """Reconstruct Linear→Tanh→…→Linear from flat '<idx>.weight' state dict."""
    indices = sorted({int(k.split(".")[0]) for k in state_dict if k.endswith(".weight")})
    layers: list[nn.Module] = []
    for pos, idx in enumerate(indices):
        w   = state_dict[f"{idx}.weight"]
        b   = state_dict[f"{idx}.bias"]
        lin = nn.Linear(int(w.shape[1]), int(w.shape[0]))
        with torch.no_grad():
            lin.weight.copy_(w)
            lin.bias.copy_(b)
        layers.append(lin)
        if pos < len(indices) - 1:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)
