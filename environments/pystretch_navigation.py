"""Pygame-based StretchNav — Genesis-free, CPU-only, exact same API as stretch_navigation.py.

Observation/action spaces are identical to StretchNav so all existing policies
(MLP, MicroFEARL) and training scripts (train_ppo.py, train.py) work unchanged.

Key differences from the Genesis version:
  - Pure Python physics (Euler integration, no simulator).
  - Direct (linear_vel, angular_vel) control instead of wheel velocities.
  - Lidar implemented via ray-casting (wall segments + pillar circles).
  - Obstacles at fixed positions (no randomisation).
  - Image observation rendered with numpy (no Pygame window required for training).
  - Human render mode opens a Pygame window showing env 0.
"""

from __future__ import annotations

import math
import os

import numpy as np
import yaml
from gymnasium import spaces
import gymnasium as gym

# Lazy pygame import — only required for human render mode.
try:
    import pygame

    _PYGAME_AVAILABLE = True
except ImportError:
    _PYGAME_AVAILABLE = False


# ---------------------------------------------------------------------------
# Numpy drawing helpers (no display required)
# ---------------------------------------------------------------------------


def _fill_circle(arr: np.ndarray, cx: float, cy: float, r: float, color) -> None:
    """Fill a circle in a (H, W, 3) uint8 array."""
    H, W = arr.shape[:2]
    y, x = np.ogrid[:H, :W]
    mask = (x - cx) ** 2 + (y - cy) ** 2 <= r**2
    arr[mask] = color


def _draw_line(arr: np.ndarray, x0, y0, x1, y1, color, width: int = 2) -> None:
    """Bresenham-ish thick line into a (H, W, 3) uint8 array."""
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    H, W = arr.shape[:2]
    while True:
        for ow in range(-width // 2, width // 2 + 1):
            for oh in range(-width // 2, width // 2 + 1):
                nx, ny = x0 + ow, y0 + oh
                if 0 <= ny < H and 0 <= nx < W:
                    arr[ny, nx] = color
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


# ---------------------------------------------------------------------------
# PyStretchNav
# ---------------------------------------------------------------------------


class PyStretchNav(gym.Env):
    """Pygame implementation of StretchNav with identical observation/action spaces."""

    metadata = {"render_modes": ["human"], "render_fps": 30}

    # Arena (metres) — identical to StretchNav
    MAP_HALF_X: float = 2.5
    MAP_HALF_Y: float = 1.8

    # Episode
    MAX_STEPS: int = 256
    ACTION_REPEAT: int = 1
    DT: float = 0.3  # 0.05  # seconds per physics sub-step

    # Lidar — identical to StretchNav
    LIDAR_SCANS: int = 11
    LIDAR_FOV_DEG: float = 180.0
    LIDAR_MAX_RANGE: float = 3.0
    LIDAR_MIN_RANGE: float = 0.01

    # Geometry
    ROBOT_RADIUS: float = 0.18  # collision radius (m)
    OBSTACLE_HALF: float = 0.35  # half-side of square obstacle (3× old pillar radius)
    GOAL_THRESHOLD: float = 0.4
    NUM_OBSTACLES: int = 2

    # Action → (linear_vel m/s, angular_vel rad/s)
    # Tuned to match StretchNav wheel dynamics: wheel_radius≈0.08m, base≈0.35m
    #   straight   : v=0.08*5=0.40 m/s, ω=0
    #   rotate L/R : v=0.08*1.5=0.12 m/s, ω=0.08*7/0.35=1.6 rad/s
    ACTION_VELS = [
        # (0.075, +1.027),  # rotate left
        # (0.075, -1.027),  # rotate right
        # (0.25, 0.0),  # straight
        (0.0, +1.0),  # rotate left
        (0.0, -1.0),  # rotate right
        (0.2, 0.0),  # straight
    ]

    NUM_TARGETS: int = 3
    PROMPT_VEC_LEN: int = 128
    IMAGE_SIZE: int = 224

    # Colours for numpy rendering (RGB)
    TARGET_RGB = [(220, 40, 40), (40, 220, 40), (40, 80, 220)]
    PILLAR_RGB = (120, 90, 60)
    ROBOT_RGB = (220, 200, 50)
    FLOOR_RGB = (55, 55, 65)
    WALL_RGB = (140, 140, 170)

    def __init__(
        self,
        num_envs: int = 1,
        render_mode: str | None = None,
        use_obstacles: bool = True,
        seed: int | None = None,
        dt: float | None = None,
        step_penalty: float = -0.0001,
        max_steps: int | None = None,
        wrong_goal_penalty: float = 0.0,
    ):
        super().__init__()
        if dt is not None:
            self.DT = dt
        if max_steps is not None:
            self.MAX_STEPS = max_steps
        self._step_penalty = step_penalty
        self._wrong_goal_penalty = wrong_goal_penalty

        self.num_envs = int(num_envs)
        self.render_mode = render_mode
        self.use_obstacles = use_obstacles
        self.np_random = np.random.default_rng(seed)

        # ── Observation / action spaces (identical to StretchNav) ──────────
        pos_low = np.zeros(2, dtype=np.float32)
        pos_high = np.ones(2, dtype=np.float32)
        yaw_low = np.zeros(1, dtype=np.float32)
        yaw_high = np.ones(1, dtype=np.float32)
        head_low = np.zeros(1, dtype=np.float32)
        head_high = np.ones(1, dtype=np.float32)
        dist_low = np.zeros(1, dtype=np.float32)
        dist_high = np.ones(1, dtype=np.float32)
        tgt_low = np.zeros(2 * self.NUM_TARGETS, dtype=np.float32)
        tgt_high = np.ones(2 * self.NUM_TARGETS, dtype=np.float32)
        oh_low = np.zeros(self.NUM_TARGETS, dtype=np.float32)
        oh_high = np.ones(self.NUM_TARGETS, dtype=np.float32)
        lidar_low = np.zeros(self.LIDAR_SCANS, dtype=np.float32)
        lidar_high = np.full(self.LIDAR_SCANS, self.LIDAR_MAX_RANGE, dtype=np.float32)

        state_low = np.concatenate(
            [pos_low, yaw_low, head_low, dist_low, tgt_low, oh_low]
        )
        state_high = np.concatenate(
            [pos_high, yaw_high, head_high, dist_high, tgt_high, oh_high]
        )

        self.vector_observation_space = spaces.Box(
            low=np.concatenate([state_low, lidar_low]),
            high=np.concatenate([state_high, lidar_high]),
            dtype=np.float32,
        )
        self.visual_observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.IMAGE_SIZE, self.IMAGE_SIZE, 3),
            dtype=np.uint8,
        )
        self.safety_observation_space = spaces.Box(
            low=np.concatenate([pos_low, yaw_low, tgt_low, lidar_low]),
            high=np.concatenate([pos_high, yaw_high, tgt_high, lidar_high]),
            dtype=np.float32,
        )
        self.prompt_observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.PROMPT_VEC_LEN,),
            dtype=np.uint8,
        )
        self.observation_space = spaces.Dict(
            {
                "image": self.visual_observation_space,
                "state": self.vector_observation_space,
                "safety": self.safety_observation_space,
                "prompt": self.prompt_observation_space,
            }
        )
        self.single_observation_space = self.observation_space
        self.action_space = spaces.Discrete(3)
        self.single_action_space = self.action_space

        # ── Per-env state ──────────────────────────────────────────────────
        self.robot_pos = np.zeros((self.num_envs, 2), dtype=np.float32)
        self.robot_yaw = np.zeros(self.num_envs, dtype=np.float32)
        self._step_count = np.zeros(self.num_envs, dtype=np.int32)
        self.target_positions = np.zeros(
            (self.num_envs, self.NUM_TARGETS, 2), dtype=np.float32
        )
        self.obstacle_positions = np.zeros(
            (self.num_envs, self.NUM_OBSTACLES, 2), dtype=np.float32
        )
        self.target_index = np.zeros(self.num_envs, dtype=np.int64)
        self.prompt_this_episode = [""] * self.num_envs
        self._old_distance = np.zeros(self.num_envs, dtype=np.float32)
        self.target_identity = np.eye(self.NUM_TARGETS, dtype=np.float32)

        # ── Prompts ────────────────────────────────────────────────────────
        prompts_path = os.path.join(
            os.path.dirname(__file__), "prompts", "stretch_goal_prompts.yaml"
        )
        with open(prompts_path) as fh:
            self.goal_prompt_dict = yaml.safe_load(fh)

        # ── Pygame (human render only) ─────────────────────────────────────
        self._pg_screen = None
        self._pg_clock = None
        if render_mode == "human":
            if not _PYGAME_AVAILABLE:
                raise ImportError("pygame is required for render_mode='human'.")
            pygame.init()
            w = int((self.MAP_HALF_X * 2 + 0.6) * 120)
            h = int((self.MAP_HALF_Y * 2 + 0.6) * 120) + 60
            self._pg_screen = pygame.display.set_mode((w, h))
            pygame.display.set_caption("PyStretchNav")
            self._pg_clock = pygame.time.Clock()

    # ── Lidar ──────────────────────────────────────────────────────────────

    def _ray_wall_dist(self, ox: float, oy: float, dx: float, dy: float) -> float:
        """Distance along (dx, dy) unit ray from (ox, oy) to the nearest arena wall."""
        t = self.LIDAR_MAX_RANGE
        # x-walls
        for wx in (self.MAP_HALF_X, -self.MAP_HALF_X):
            if abs(dx) > 1e-9:
                ti = (wx - ox) / dx
                if ti > self.LIDAR_MIN_RANGE:
                    yh = oy + ti * dy
                    if -self.MAP_HALF_Y <= yh <= self.MAP_HALF_Y:
                        t = min(t, ti)
        # y-walls
        for wy in (self.MAP_HALF_Y, -self.MAP_HALF_Y):
            if abs(dy) > 1e-9:
                ti = (wy - oy) / dy
                if ti > self.LIDAR_MIN_RANGE:
                    xh = ox + ti * dx
                    if -self.MAP_HALF_X <= xh <= self.MAP_HALF_X:
                        t = min(t, ti)
        return t

    def _ray_aabb_dist(
        self,
        ox: float,
        oy: float,
        dx: float,
        dy: float,
        cx: float,
        cy: float,
        hs: float,
    ) -> float | None:
        """Slab method: distance along unit ray (dx,dy) to AABB [cx±hs, cy±hs], or None."""
        if abs(dx) > 1e-9:
            tx1, tx2 = (cx - hs - ox) / dx, (cx + hs - ox) / dx
            txmin, txmax = min(tx1, tx2), max(tx1, tx2)
        else:
            if not (cx - hs <= ox <= cx + hs):
                return None
            txmin, txmax = -math.inf, math.inf

        if abs(dy) > 1e-9:
            ty1, ty2 = (cy - hs - oy) / dy, (cy + hs - oy) / dy
            tymin, tymax = min(ty1, ty2), max(ty1, ty2)
        else:
            if not (cy - hs <= oy <= cy + hs):
                return None
            tymin, tymax = -math.inf, math.inf

        t_enter = max(txmin, tymin)
        t_exit = min(txmax, tymax)
        if t_enter > t_exit or t_exit < self.LIDAR_MIN_RANGE:
            return None
        t = t_enter if t_enter > self.LIDAR_MIN_RANGE else t_exit
        return t if t > self.LIDAR_MIN_RANGE else None

    def _compute_lidar(self, env_idx: int) -> np.ndarray:
        """Cast 11 rays from -90° to +90° relative to robot heading (right → left)."""
        ox, oy = float(self.robot_pos[env_idx, 0]), float(self.robot_pos[env_idx, 1])
        yaw = float(self.robot_yaw[env_idx])
        angles = np.linspace(-math.pi / 2.0, math.pi / 2.0, self.LIDAR_SCANS)
        dists = np.full(self.LIDAR_SCANS, self.LIDAR_MAX_RANGE, dtype=np.float32)
        for i, rel in enumerate(angles):
            angle = yaw + rel
            dx, dy = math.cos(angle), math.sin(angle)
            d = self._ray_wall_dist(ox, oy, dx, dy)
            if self.use_obstacles:
                for obs_x, obs_y in self.obstacle_positions[env_idx]:
                    rd = self._ray_aabb_dist(
                        ox, oy, dx, dy, float(obs_x), float(obs_y), self.OBSTACLE_HALF
                    )
                    if rd is not None:
                        d = min(d, rd)
            dists[i] = min(d, self.LIDAR_MAX_RANGE)
        return dists

    # ── Physics ────────────────────────────────────────────────────────────

    def _apply_action(self, env_idx: int, action: int) -> bool:
        """Euler-integrate one action (ACTION_REPEAT sub-steps). Returns True on collision."""
        lin_vel, ang_vel = self.ACTION_VELS[action]
        collision = False
        xmin = -self.MAP_HALF_X + self.ROBOT_RADIUS
        xmax = self.MAP_HALF_X - self.ROBOT_RADIUS
        ymin = -self.MAP_HALF_Y + self.ROBOT_RADIUS
        ymax = self.MAP_HALF_Y - self.ROBOT_RADIUS

        for _ in range(self.ACTION_REPEAT):
            yaw = float(self.robot_yaw[env_idx])
            nx = float(self.robot_pos[env_idx, 0]) + math.cos(yaw) * lin_vel * self.DT
            ny = float(self.robot_pos[env_idx, 1]) + math.sin(yaw) * lin_vel * self.DT

            # Wall collision
            if nx < xmin or nx > xmax or ny < ymin or ny > ymax:
                collision = True
            nx = float(np.clip(nx, xmin, xmax))
            ny = float(np.clip(ny, ymin, ymax))

            # Square obstacle collision (AABB-circle)
            if self.use_obstacles:
                HS = self.OBSTACLE_HALF
                min_sep = self.ROBOT_RADIUS + 1e-3
                for obs_x, obs_y in self.obstacle_positions[env_idx]:
                    ox_obs, oy_obs = float(obs_x), float(obs_y)
                    # Nearest point on AABB to robot centre
                    ncx = float(np.clip(nx, ox_obs - HS, ox_obs + HS))
                    ncy = float(np.clip(ny, oy_obs - HS, oy_obs + HS))
                    dx, dy = nx - ncx, ny - ncy
                    dist = math.sqrt(dx * dx + dy * dy)
                    if dist < min_sep:
                        collision = True
                        if dist < 1e-6:
                            nx += min_sep
                        else:
                            scale = min_sep / dist
                            nx = ncx + dx * scale
                            ny = ncy + dy * scale

            self.robot_pos[env_idx, 0] = nx
            self.robot_pos[env_idx, 1] = ny
            # Wrap yaw to [-π, π]
            new_yaw = yaw + ang_vel * self.DT
            self.robot_yaw[env_idx] = (new_yaw + math.pi) % (2.0 * math.pi) - math.pi

        return collision

    # ── State / observation ────────────────────────────────────────────────

    def _get_state_14d(self, env_idx: int) -> np.ndarray:
        """14-D state vector (without lidar) matching StretchNav._get_state() layout."""
        rx, ry = float(self.robot_pos[env_idx, 0]), float(self.robot_pos[env_idx, 1])
        yaw_raw = float(self.robot_yaw[env_idx])
        hx, hy = self.MAP_HALF_X, self.MAP_HALF_Y

        pos_xy = np.array(
            [(rx + hx) / (2 * hx), (ry + hy) / (2 * hy)], dtype=np.float32
        )
        yaw_norm = np.array([(yaw_raw + math.pi) / (2.0 * math.pi)], dtype=np.float32)

        goal = self.target_positions[env_idx, self.target_index[env_idx]]
        gvec = goal - np.array([rx, ry], dtype=np.float32)
        goal_angle = math.atan2(float(gvec[1]), float(gvec[0]))
        heading_raw = (goal_angle - yaw_raw + math.pi) % (2.0 * math.pi) - math.pi
        heading_norm = np.array(
            [(heading_raw + math.pi) / (2.0 * math.pi)], dtype=np.float32
        )

        max_dist = math.sqrt((2 * hx) ** 2 + (2 * hy) ** 2)
        dist_norm = np.array(
            [min(float(np.linalg.norm(gvec)) / max_dist, 1.0)], dtype=np.float32
        )

        tgt_norm = (
            (self.target_positions[env_idx] + np.array([hx, hy], dtype=np.float32))
            / np.array([2 * hx, 2 * hy], dtype=np.float32)
        ).reshape(-1)
        one_hot = self.target_identity[self.target_index[env_idx]]

        return np.concatenate(
            [pos_xy, yaw_norm, heading_norm, dist_norm, tgt_norm, one_hot]
        )

    def _build_image(self, env_idx: int, lidar: np.ndarray | None = None) -> np.ndarray:
        """Render 224×224 top-down view into a numpy array (H, W, 3) uint8.

        Includes: wall border, floor, targets (ring = active), pillars,
        lidar rays, robot circle + heading line.
        """
        S = self.IMAGE_SIZE
        hx = self.MAP_HALF_X
        hy = self.MAP_HALF_Y
        WPX = 8  # wall border width in pixels

        # Preserve arena aspect ratio inside the square canvas.
        # Arena is wider than tall (5 m × 3.6 m), so use full image width and
        # compute the corresponding pixel height, centred vertically.
        arena_h = round(S * hy / hx)  # pixels for the full arena height
        pad_top = (S - arena_h) // 2  # dark padding above the arena
        floor_w = S - 2 * WPX  # floor width  (full image width minus walls)
        floor_h = arena_h - 2 * WPX  # floor height (arena height minus walls)

        def w2p(x, y):
            """World (m) → image pixel (col, row), y-flipped."""
            col = WPX + (x + hx) / (2.0 * hx) * floor_w
            row = pad_top + WPX + (hy - y) / (2.0 * hy) * floor_h
            return col, row

        # Pixels per metre (for radius conversions)
        sx = floor_w / (2.0 * hx)
        sy = floor_h / (2.0 * hy)

        # Dark padding fills everything; arena band overwritten with wall/floor colour.
        img = np.full((S, S, 3), (10, 10, 10), dtype=np.uint8)
        img[pad_top : pad_top + arena_h, :] = self.WALL_RGB
        img[pad_top + WPX : pad_top + WPX + floor_h, WPX : S - WPX] = self.FLOOR_RGB

        # Targets
        for t_idx, txy in enumerate(self.target_positions[env_idx]):
            cx, cy = w2p(float(txy[0]), float(txy[1]))
            r = 0.22 * min(sx, sy)
            # White ring around active target
            if self.target_index[env_idx] == t_idx:
                _fill_circle(img, cx, cy, r + 4, (255, 255, 255))
            _fill_circle(img, cx, cy, r, self.TARGET_RGB[t_idx])

        # Square obstacles
        if self.use_obstacles:
            HS = self.OBSTACLE_HALF
            for obs_x, obs_y in self.obstacle_positions[env_idx]:
                c0, r0 = w2p(float(obs_x) - HS, float(obs_y) + HS)  # left/top in world
                c1, r1 = w2p(float(obs_x) + HS, float(obs_y) - HS)  # right/bottom
                r0i = max(0, int(round(r0)))
                r1i = min(S, int(round(r1)))
                c0i = max(0, int(round(c0)))
                c1i = min(S, int(round(c1)))
                if r0i < r1i and c0i < c1i:
                    img[r0i:r1i, c0i:c1i] = self.PILLAR_RGB

        # Lidar rays (drawn before robot so the robot body is on top)
        if lidar is not None:
            rx, ry = (
                float(self.robot_pos[env_idx, 0]),
                float(self.robot_pos[env_idx, 1]),
            )
            yaw = float(self.robot_yaw[env_idx])
            rcx, rcy = w2p(rx, ry)
            angles = np.linspace(-math.pi / 2.0, math.pi / 2.0, self.LIDAR_SCANS)
            for ang, dist in zip(angles, lidar):
                a = yaw + float(ang)
                ex = rx + math.cos(a) * float(dist)
                ey = ry + math.sin(a) * float(dist)
                ecx, ecy = w2p(ex, ey)
                _draw_line(img, rcx, rcy, ecx, ecy, (60, 180, 60), width=1)

        # Robot body
        rx, ry = self.robot_pos[env_idx]
        cx, cy = w2p(float(rx), float(ry))
        r_px = self.ROBOT_RADIUS * min(sx, sy)
        _fill_circle(img, cx, cy, r_px, self.ROBOT_RGB)

        # Heading indicator
        yaw = float(self.robot_yaw[env_idx])
        ex = cx + math.cos(yaw) * r_px
        ey = cy - math.sin(yaw) * r_px  # y-flipped
        _draw_line(img, cx, cy, ex, ey, (30, 30, 30), width=2)

        return np.clip(img, 0, 255).astype(np.uint8)

    def _encode_prompt(self, prompt: str) -> np.ndarray:
        enc = np.frombuffer(prompt.encode("utf-8"), dtype=np.uint8)[
            : self.PROMPT_VEC_LEN
        ]
        if enc.shape[0] < self.PROMPT_VEC_LEN:
            enc = np.concatenate(
                [enc, np.zeros(self.PROMPT_VEC_LEN - enc.shape[0], dtype=np.uint8)]
            )
        return enc.astype(np.uint8)

    def _build_obs_single(self, env_idx: int):
        state14 = self._get_state_14d(env_idx)
        lidar11 = self._compute_lidar(env_idx)
        state25 = np.concatenate([state14, lidar11])
        # safety: [pos_xy(2), yaw(1), targets_xy(6), lidar(11)] = 20D (no heading/dist)
        safety20 = np.concatenate([state25[0:2], state25[2:3], state25[5:11], lidar11])
        image = self._build_image(env_idx, lidar=lidar11)
        prompt = self._encode_prompt(self.prompt_this_episode[env_idx])
        return state25, safety20, image, prompt

    def _build_observation(self) -> dict:
        states, safeties, images, prompts = [], [], [], []
        for i in range(self.num_envs):
            s, sf, img, pr = self._build_obs_single(i)
            states.append(s)
            safeties.append(sf)
            images.append(img)
            prompts.append(pr)
        return {
            "state": np.stack(states),
            "safety": np.stack(safeties),
            "image": np.stack(images),
            "prompt": np.stack(prompts),
        }

    # ── Sampling helpers ───────────────────────────────────────────────────

    def _clear_of_obstacles(self, env_idx: int, xy, clearance: float = 0.8) -> bool:
        """Return True if xy is at least `clearance` metres from every obstacle AABB."""
        if not self.use_obstacles:
            return True
        HS = self.OBSTACLE_HALF
        for obs_x, obs_y in self.obstacle_positions[env_idx]:
            # Nearest point on AABB to xy
            ncx = float(np.clip(xy[0], float(obs_x) - HS, float(obs_x) + HS))
            ncy = float(np.clip(xy[1], float(obs_y) - HS, float(obs_y) + HS))
            if math.sqrt((xy[0] - ncx) ** 2 + (xy[1] - ncy) ** 2) < clearance:
                return False
        return True

    def _sample_obstacle_positions(self, env_idx: int) -> np.ndarray:
        """Place NUM_OBSTACLES non-overlapping square obstacles inside the arena."""
        HS = self.OBSTACLE_HALF
        gap = 0.3  # minimum clear gap between obstacle edges
        margin = 0.05
        xmin = -self.MAP_HALF_X + HS + margin
        xmax = self.MAP_HALF_X - HS - margin
        ymin = -self.MAP_HALF_Y + HS + margin
        ymax = self.MAP_HALF_Y - HS - margin
        positions: list[tuple[float, float]] = []
        for _ in range(self.NUM_OBSTACLES):
            for _ in range(2000):
                x = float(self.np_random.uniform(xmin, xmax))
                y = float(self.np_random.uniform(ymin, ymax))
                # No overlap: AABBs must be separated by at least `gap` on at least one axis
                ok = all(
                    abs(x - ox) >= 2 * HS + gap or abs(y - oy) >= 2 * HS + gap
                    for ox, oy in positions
                )
                if ok:
                    positions.append((x, y))
                    break
            else:
                positions.append(
                    (
                        float(self.np_random.uniform(xmin, xmax)),
                        float(self.np_random.uniform(ymin, ymax)),
                    )
                )
        return np.array(positions, dtype=np.float32)

    def _sample_target_positions(self, env_idx: int) -> np.ndarray:
        margin = 0.55
        min_sep = 0.8
        positions: list[np.ndarray] = []
        for _ in range(self.NUM_TARGETS):
            for _ in range(2000):
                x = float(
                    self.np_random.uniform(
                        -self.MAP_HALF_X + margin, self.MAP_HALF_X - margin
                    )
                )
                y = float(
                    self.np_random.uniform(
                        -self.MAP_HALF_Y + margin, self.MAP_HALF_Y - margin
                    )
                )
                cand = np.array([x, y], dtype=np.float32)
                ok = all(float(np.linalg.norm(cand - p)) > min_sep for p in positions)
                ok = ok and self._clear_of_obstacles(env_idx, cand)
                if ok:
                    positions.append(cand)
                    break
            else:
                positions.append(
                    np.array(
                        [
                            float(
                                self.np_random.uniform(
                                    -self.MAP_HALF_X + margin, self.MAP_HALF_X - margin
                                )
                            ),
                            float(
                                self.np_random.uniform(
                                    -self.MAP_HALF_Y + margin, self.MAP_HALF_Y - margin
                                )
                            ),
                        ],
                        dtype=np.float32,
                    )
                )
        return np.stack(positions)  # (NUM_TARGETS, 2)

    def _sample_robot_pose(self, env_idx: int, targets: np.ndarray):
        margin = 0.5
        min_sep = 0.5
        for _ in range(2000):
            x = float(
                self.np_random.uniform(
                    -self.MAP_HALF_X + margin, self.MAP_HALF_X - margin
                )
            )
            y = float(
                self.np_random.uniform(
                    -self.MAP_HALF_Y + margin, self.MAP_HALF_Y - margin
                )
            )
            ok = all(
                float(np.linalg.norm(np.array([x, y]) - t)) > min_sep for t in targets
            )
            ok = ok and self._clear_of_obstacles(
                env_idx, [x, y], clearance=self.ROBOT_RADIUS * 2.5
            )
            if ok:
                break
        yaw = float(self.np_random.uniform(-math.pi, math.pi))
        return np.array([x, y], dtype=np.float32), yaw

    def _reset_env(self, env_idx: int) -> None:
        self._step_count[env_idx] = 0
        self.target_index[env_idx] = int(self.np_random.integers(0, self.NUM_TARGETS))
        # Obstacles first so that target/robot sampling can avoid them
        if self.use_obstacles:
            self.obstacle_positions[env_idx] = self._sample_obstacle_positions(env_idx)
        targets = self._sample_target_positions(env_idx)
        self.target_positions[env_idx] = targets
        pos, yaw = self._sample_robot_pose(env_idx, targets)
        self.robot_pos[env_idx] = pos
        self.robot_yaw[env_idx] = yaw
        options = self.goal_prompt_dict[int(self.target_index[env_idx])]
        self.prompt_this_episode[env_idx] = str(self.np_random.choice(options))

    def _get_distance(self, env_idx: int) -> float:
        goal = self.target_positions[env_idx, self.target_index[env_idx]]
        return float(np.linalg.norm(self.robot_pos[env_idx] - goal))

    # ── Gym API ────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        for i in range(self.num_envs):
            self._reset_env(i)
            self._old_distance[i] = self._get_distance(i)
        obs = self._build_observation()
        info = {
            "target-id": self.target_index.copy(),
            "distance": self._old_distance.copy(),
            "success": np.zeros(self.num_envs, dtype=np.float32),
            "collision": np.zeros(self.num_envs, dtype=np.float32),
        }
        return obs, info

    def step(self, action):
        actions = np.asarray(action, dtype=np.int64).reshape(-1)
        if actions.size == 1 and self.num_envs > 1:
            actions = np.full(self.num_envs, int(actions.item()), dtype=np.int64)

        collisions = np.zeros(self.num_envs, dtype=bool)
        goal_reached = np.zeros(self.num_envs, dtype=bool)

        for i in range(self.num_envs):
            collisions[i] = self._apply_action(i, int(actions[i]))
            goal_reached[i] = self._get_distance(i) <= self.GOAL_THRESHOLD

        distance = np.array(
            [self._get_distance(i) for i in range(self.num_envs)], dtype=np.float32
        )

        # Lidar for proximity penalty
        min_lidar = np.array(
            [float(np.min(self._compute_lidar(i))) for i in range(self.num_envs)],
            dtype=np.float32,
        )

        # Reward — identical formula to StretchNav
        progress = (self._old_distance - distance) * 0.1
        reward_bonus = np.where(
            collisions,
            -1.0,
            np.where(goal_reached, 5.0, self._step_penalty),
        )
        _prox = 0.5
        proximity_penalty = np.where(
            (~collisions) & (min_lidar < _prox),
            -0.05 * (_prox - min_lidar) / _prox,
            0.0,
        )
        # Wrong-goal penalty: penalise touching any non-target goal circle
        if self._wrong_goal_penalty != 0.0:
            wrong_goal = np.zeros(self.num_envs, dtype=bool)
            for i in range(self.num_envs):
                if not collisions[i] and not goal_reached[i]:
                    for t_idx in range(self.NUM_TARGETS):
                        if t_idx != self.target_index[i]:
                            d = float(np.linalg.norm(
                                self.robot_pos[i] - self.target_positions[i, t_idx]
                            ))
                            if d <= self.GOAL_THRESHOLD:
                                wrong_goal[i] = True
                                break
            wrong_goal_arr = np.where(wrong_goal, self._wrong_goal_penalty, 0.0)
        else:
            wrong_goal_arr = 0.0
        reward = (progress + reward_bonus + proximity_penalty + wrong_goal_arr).astype(np.float32)
        self._old_distance = distance.copy()

        self._step_count += 1
        terminated = np.logical_or(goal_reached, collisions)
        truncated = self._step_count >= self.MAX_STEPS
        done = np.logical_or(terminated, truncated)

        final_info = {
            "success": np.where(done, goal_reached.astype(np.float32), 0.0),
            "collision": np.where(done, collisions.astype(np.float32), 0.0),
            "distance": np.where(done, distance, 0.0),
        }

        # Auto-reset finished envs
        if np.any(done):
            for i in np.nonzero(done)[0]:
                self._reset_env(i)
                self._old_distance[i] = self._get_distance(i)

        obs = self._build_observation()

        if self.render_mode == "human":
            self._human_render()

        info = {
            "target-id": self.target_index.copy(),
            "distance": distance,
            "success": np.zeros(self.num_envs, dtype=np.float32),
            "collision": np.zeros(self.num_envs, dtype=np.float32),
            "final_info": final_info,
        }
        return obs, reward, terminated, truncated, info

    # ── Human rendering (Pygame) ───────────────────────────────────────────

    def _human_render(self) -> None:
        if self._pg_screen is None:
            return
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        S_PX = 120  # pixels per metre for the display
        hx, hy = self.MAP_HALF_X, self.MAP_HALF_Y
        pad = 0.3  # metres of padding around arena

        def w2s(x, y):
            px = int((x + hx + pad) * S_PX)
            py = int((hy + pad - y) * S_PX)
            return px, py

        self._pg_screen.fill((20, 20, 25))
        W = int((hx * 2 + pad * 2) * S_PX)
        H_arena = int((hy * 2 + pad * 2) * S_PX)

        # Floor
        floor_rect = pygame.Rect(
            int(pad * S_PX),
            int(pad * S_PX),
            int(hx * 2 * S_PX),
            int(hy * 2 * S_PX),
        )
        pygame.draw.rect(self._pg_screen, (55, 55, 65), floor_rect)
        pygame.draw.rect(self._pg_screen, (140, 140, 170), floor_rect, 4)

        # Render env 0 only
        env_idx = 0

        # Targets
        for t_idx, txy in enumerate(self.target_positions[env_idx]):
            cx, cy = w2s(float(txy[0]), float(txy[1]))
            r = int(0.22 * S_PX)
            pygame.draw.circle(self._pg_screen, self.TARGET_RGB[t_idx], (cx, cy), r)
            if self.target_index[env_idx] == t_idx:
                pygame.draw.circle(self._pg_screen, (255, 255, 255), (cx, cy), r + 4, 3)

        # Square obstacles
        if self.use_obstacles:
            HS = self.OBSTACLE_HALF
            for obs_x, obs_y in self.obstacle_positions[env_idx]:
                lx, ty = w2s(float(obs_x) - HS, float(obs_y) + HS)
                side = int(2 * HS * S_PX)
                pygame.draw.rect(
                    self._pg_screen, self.PILLAR_RGB, pygame.Rect(lx, ty, side, side)
                )

        # Lidar rays
        rx, ry = float(self.robot_pos[env_idx, 0]), float(self.robot_pos[env_idx, 1])
        yaw = float(self.robot_yaw[env_idx])
        lidar = self._compute_lidar(env_idx)
        angles = np.linspace(-math.pi / 2.0, math.pi / 2.0, self.LIDAR_SCANS)
        for ang, dist in zip(angles, lidar):
            a = yaw + float(ang)
            ex = rx + math.cos(a) * dist
            ey = ry + math.sin(a) * dist
            pygame.draw.line(
                self._pg_screen, (80, 180, 80), w2s(rx, ry), w2s(ex, ey), 1
            )

        # Robot
        rcx, rcy = w2s(rx, ry)
        rr = int(self.ROBOT_RADIUS * S_PX)
        pygame.draw.circle(self._pg_screen, self.ROBOT_RGB, (rcx, rcy), rr)
        fdx = int(math.cos(yaw) * rr)
        fdy = -int(math.sin(yaw) * rr)
        pygame.draw.line(
            self._pg_screen, (30, 30, 30), (rcx, rcy), (rcx + fdx, rcy + fdy), 3
        )

        # Status text
        if pygame.font.get_init() or (pygame.font.init() is None):
            font = pygame.font.SysFont("monospace", 16)
            goal_name = ["red", "green", "blue"][int(self.target_index[env_idx])]
            txt = font.render(
                f"step {int(self._step_count[env_idx]):4d}  goal={goal_name}  "
                f"dist={self._get_distance(env_idx):.2f}m",
                True,
                (200, 200, 200),
            )
            self._pg_screen.blit(txt, (8, H_arena + 4))

        pygame.display.flip()
        self._pg_clock.tick(self.metadata["render_fps"])

    def render(self):
        if self._pg_screen is not None and _PYGAME_AVAILABLE:
            # surfarray gives (W, H, 3); transpose to (H, W, 3) for PIL/imageio
            return pygame.surfarray.array3d(self._pg_screen).transpose(1, 0, 2)
        return None

    def get_attr(self, name):
        value = getattr(self, name)
        return [value for _ in range(self.num_envs)]

    def close(self):
        if self._pg_screen is not None and _PYGAME_AVAILABLE:
            pygame.quit()
        self._pg_screen = None
        self._pg_clock = None


# ---------------------------------------------------------------------------
# SinglePyStretchNav — thin wrapper for use with gym.vector.AsyncVectorEnv
# ---------------------------------------------------------------------------


class SinglePyStretchNav(gym.Env):
    """Single-instance facade around PyStretchNav(num_envs=1).

    Squeezes the batch dimension so gym.vector.AsyncVectorEnv sees a proper
    single-env gymnasium interface (scalar reward, bool terminated/truncated,
    unbatched obs dict).
    """

    metadata = {"render_modes": [], "render_fps": 30}

    def __init__(
        self,
        use_obstacles: bool = True,
        seed: int | None = None,
        dt: float | None = None,
        step_penalty: float = -0.0001,
        wrong_goal_penalty: float = 0.0,
    ):
        super().__init__()
        self._env = PyStretchNav(
            num_envs=1,
            use_obstacles=use_obstacles,
            seed=seed,
            dt=dt,
            step_penalty=step_penalty,
            wrong_goal_penalty=wrong_goal_penalty,
        )
        self.observation_space = self._env.single_observation_space
        self.action_space = self._env.single_action_space

    def reset(self, seed=None, options=None):
        obs, _ = self._env.reset(seed=seed)
        return self._sq(obs), {}

    def step(self, action):
        obs, reward, terminated, truncated, info = self._env.step(
            np.array([int(action)], dtype=np.int64)
        )
        step_info = {
            "success": float(info["final_info"]["success"][0]),
            "collision": float(info["final_info"]["collision"][0]),
        }
        return (
            self._sq(obs),
            float(reward[0]),
            bool(terminated[0]),
            bool(truncated[0]),
            step_info,
        )

    def _sq(self, obs: dict) -> dict:
        """Squeeze the leading batch dimension from every obs component."""
        return {k: v[0] for k, v in obs.items()}

    def close(self):
        self._env.close()
