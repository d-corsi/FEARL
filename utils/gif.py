"""GIF generation utilities: single-policy episode GIF."""

from __future__ import annotations

import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from utils.common import obs_to_tensors
from utils.console import C
from utils.env_factory import create_environment


def _decode_prompt(obs: dict) -> str:
    arr = np.asarray(obs["prompt"])
    if arr.ndim == 2:
        arr = arr[0]
    return bytes(arr.astype(np.uint8)).rstrip(b"\x00").decode("utf-8", errors="replace")


def _format_state_lines(obs: dict, env_name: str) -> list[str]:
    """Return per-component state lines rounded to 1 decimal, fitting ~37 chars each."""
    s = np.asarray(obs["state"])
    if s.ndim == 2:
        s = s[0]
    f = lambda v: f"{float(v):.1f}"  # noqa: E731

    if env_name == "pystretch":
        # 25-D: pos(2) yaw(1) heading(1) dist(1) tgts_xy(6) one_hot(3) lidar(11)
        goal = int(np.argmax(s[11:14]))
        lidar = s[14:]
        mid = len(lidar) // 2 + 1
        return [
            f"x={f(s[0])} y={f(s[1])}  yw={f(s[2])} hd={f(s[3])} d={f(s[4])}",
            f"t0=({f(s[5])},{f(s[6])}) t1=({f(s[7])},{f(s[8])})",
            f"t2=({f(s[9])},{f(s[10])}) goal={goal}",
            "ldr R>F>L: " + " ".join(f(v) for v in lidar[:mid]),
            "           " + " ".join(f(v) for v in lidar[mid:]),
        ]
    else:  # playground
        # 14-D: agent(2) tgts_xy(6) one_hot(3) obstacle(3)
        goal = int(np.argmax(s[8:11]))
        return [
            f"x={f(s[0])} y={f(s[1])}",
            f"t0=({f(s[2])},{f(s[3])}) t1=({f(s[4])},{f(s[5])})",
            f"t2=({f(s[6])},{f(s[7])}) goal={goal}",
            f"obs dx={f(s[11])} dy={f(s[12])} cl={f(s[13])}",
        ]


def _make_episode_frame(
    img: np.ndarray, prompt: str, episode: int, state_lines: list[str]
) -> np.ndarray:
    H, W      = img.shape[:2]
    header_h  = 22
    line_h    = 12
    state_h   = 4 + len(state_lines) * line_h
    footer_h  = state_h + 18
    canvas    = Image.new("RGB", (W, header_h + H + footer_h), color=(15, 15, 15))
    canvas.paste(Image.fromarray(img), (0, header_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), f"Episode {episode}", fill=(100, 200, 255))
    y = header_h + H + 4
    for line in state_lines:
        draw.text((4, y), line, fill=(220, 220, 140))
        y += line_h
    draw.text((4, y + 2), prompt[:80], fill=(180, 180, 180))
    return np.array(canvas)


def save_episode_gif(
    env_name: str,
    policy: torch.nn.Module,
    device: torch.device,
    gif_path: str,
    n_episodes: int = 5,
    gif_fps: int = 20,
    use_obstacles: bool = True,
) -> None:
    """Run the policy deterministically for n_episodes and save a single-view GIF.

    Each frame shows the environment image with the episode number in the header
    and the current goal prompt in the footer.
    """
    os.makedirs(os.path.dirname(os.path.abspath(gif_path)), exist_ok=True)
    policy.eval()

    env, _ = create_environment(env_name, num_envs=1, render=False, use_obstacles=use_obstacles)
    obs, _ = env.reset()

    frames: list[np.ndarray] = []
    ep = 0

    while ep < n_episodes:
        img = np.asarray(obs["image"])
        if img.ndim == 4:
            img = img[0]
        prompt = _decode_prompt(obs)
        state_lines = _format_state_lines(obs, env_name)
        frames.append(_make_episode_frame(img.astype(np.uint8), prompt, ep + 1, state_lines))

        with torch.no_grad():
            action = policy.forward(obs_to_tensors(obs, device), deterministic=True)[0]

        obs, _, terminated, truncated, _ = env.step(action.cpu().numpy())
        done = bool(np.any(np.asarray(terminated) | np.asarray(truncated)))
        if done:
            ep += 1
            if ep < n_episodes:
                obs, _ = env.reset()

    env.close()

    duration_ms = max(1, 1000 // gif_fps)
    pil_frames  = [Image.fromarray(f) for f in frames]
    pil_frames[0].save(gif_path, save_all=True, append_images=pil_frames[1:],
                       duration=duration_ms, loop=0, optimize=False)
    print(f"  Episode GIF → {C.BWHITE}{gif_path}{C.RST}"
          f"  ({len(frames)} frames, {n_episodes} ep @ {gif_fps} fps)")


