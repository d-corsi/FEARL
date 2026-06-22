"""Checkpoint loading and saving helpers."""

from __future__ import annotations

import os

import torch

from architecture.minifearl_policy import MiniFEARL
from architecture.mlp_policy import MLP


def build_teacher(mlp_ckpt: str, obs_space, act_space) -> MLP:
    """Load a pre-trained MLP teacher from a .pth checkpoint."""
    state_dict = torch.load(mlp_ckpt, map_location="cpu")
    hidden_dim = state_dict["action_head.0.bias"].shape[0]
    teacher    = MLP(observation_space=obs_space, action_space=act_space, hidden_dim=hidden_dim)
    teacher.load_state_dict(state_dict)
    teacher.eval()
    return teacher


def save_student(student: MiniFEARL, path: str) -> None:
    """Save student weights to path, creating parent directories as needed."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(student.state_dict(), path)
