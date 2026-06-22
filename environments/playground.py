import os
import warnings

import gymnasium as gym
import numpy as np
import pygame
import yaml
from gymnasium import spaces

warnings.filterwarnings("ignore", category=UserWarning, module=r"pygame\.pkgdata")
warnings.filterwarnings(
    "ignore", category=UserWarning, message=r".*pkg_resources is deprecated.*"
)


class Playground(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 64}

    ACTIONS = {
        0: np.array([1.0, 0.0]),  # right
        1: np.array([-1.0, 0.0]),  # left
        2: np.array([0.0, 1.0]),  # down
        3: np.array([0.0, -1.0]),  # up
    }

    def __init__(self, render_mode=None):
        super().__init__()
        self.canvas_size = 1048
        self.obs_return_size = 224
        self.prompt_vec_len = 128  # length of encoded prompt (utf-8 bytes)

        self.agent_radius = 40
        self.speed = 10
        self.num_targets = 3
        self.target_radius = 50
        self.max_steps = 250
        self.step_count = 0
        self.font_size = 80
        self._target_identity = np.eye(self.num_targets, dtype=np.float32)

        self.action_space = gym.spaces.Discrete(4)

        self.safety_observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        self.vector_observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(14,), dtype=np.float32
        )
        self.visual_observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.obs_return_size, self.obs_return_size, 3),
            dtype=np.uint8,
        )
        self.prompt_observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.prompt_vec_len,),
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

        self.render_mode = render_mode
        self.window = None
        self.clock = None

        self._reset_entities()

        with open(
            os.path.join(
                os.path.dirname(__file__), "prompts", "playground_goal_prompts.yaml"
            ),
            "r",
        ) as f:
            self.goal_prompt_dict = yaml.safe_load(f)

    def _reset_entities(self):
        def circle_rect_overlap(circle_pos, radius, rect):
            cx, cy = circle_pos
            rx, ry, rw, rh = rect
            closest_x = np.clip(cx, rx, rx + rw)
            closest_y = np.clip(cy, ry, ry + rh)
            distance = np.sqrt((cx - closest_x) ** 2 + (cy - closest_y) ** 2)
            return distance < radius

        def non_overlapping_pos(existing, radius, obstacles):
            while True:
                pos = self.np_random.integers(radius, self.canvas_size - radius, size=2)
                clear_of_entities = all(
                    np.linalg.norm(pos - e) > (radius * 2) for e in existing
                )
                clear_of_obstacles = all(
                    not circle_rect_overlap(pos, radius, rect) for rect in obstacles
                )
                if clear_of_entities and clear_of_obstacles:
                    return pos

        # self.obstacles = []
        self.obstacles = [
            pygame.Rect(
                int(self.canvas_size * 0.19), int(self.canvas_size * 0.493), 350, 80
            ),
            pygame.Rect(
                int(self.canvas_size * 0.49), int(self.canvas_size * 0.14), 80, 450
            ),
            pygame.Rect(
                int(self.canvas_size * 0.45), int(self.canvas_size * 0.75), 320, 80
            ),
        ]

        self.agent_pos = non_overlapping_pos([], self.agent_radius, self.obstacles)

        # Place targets
        self.targets = []
        for _ in range(self.num_targets):
            self.targets.append(
                non_overlapping_pos(
                    [self.agent_pos] + self.targets, self.target_radius, self.obstacles
                )
            )

        self.step_count = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_entities()
        self.target_index = self.np_random.integers(0, self.num_targets)
        self.prompt_this_episode = self.get_prompt()

        obs = self._build_observation()

        # --- Track distance for dense reward ---
        goal_pos = self.targets[self.target_index]
        self.prev_distance = np.linalg.norm(self.agent_pos - goal_pos)

        info = self._create_info_dict()

        return obs, info

    def step(self, action):
        action = self.ACTIONS[action]
        self.step_count += 1
        reward = -0.01  # small time penalty
        terminated, truncated, success = False, False, 0
        collision = False

        # --- Compute new position ---
        prev_agent_pos = self.agent_pos.copy()
        new_pos = prev_agent_pos + (action * self.speed).astype(int)

        # --- Collision checks ---
        hit_wall = np.any(new_pos < 0) or np.any(new_pos > self.canvas_size)
        agent_rect = pygame.Rect(
            new_pos[0] - self.agent_radius,
            new_pos[1] - self.agent_radius,
            self.agent_radius * 2,
            self.agent_radius * 2,
        )
        hit_obstacle = any(agent_rect.colliderect(rect) for rect in self.obstacles)

        # --- Desired goal distance ---
        goal_pos = self.targets[self.target_index]
        goal_radius = (self.target_radius + self.agent_radius) * 1.1

        # --- Collision handling ---
        if hit_wall or hit_obstacle:
            reward = -1.0
            collision = True
            terminated = True
            # self.agent_pos = prev_agent_pos
        # elif hit_obstacle:
        #     reward = -1.0
        #     collision = True
        #     self.agent_pos = prev_agent_pos
        else:
            self.agent_pos = new_pos

        # --- Dense shaping reward ---
        new_distance = np.linalg.norm(self.agent_pos - goal_pos)
        progress = (self.prev_distance - new_distance) * 0.1
        reward += progress
        self.prev_distance = new_distance

        # --- Success case ---
        if new_distance < goal_radius:
            reward = 1.0
            terminated = True
            success = 1

        # --- Step limit ---
        if self.step_count >= self.max_steps:
            truncated = True

        # --- Info dict ---
        info = self._create_info_dict(success=success, collision=collision)

        # --- Build observation ---
        obs = self._build_observation()

        return obs, reward, terminated, truncated, info

    def _create_info_dict(self, success=0, collision=False):
        return {
            "target-id": self.target_index,
            "collision": float(collision),
            "success": success,
        }

    def _build_vector_and_safety_obs(self):
        agent_norm = self.agent_pos.astype(np.float32) / self.canvas_size
        targets_norm = [
            target.astype(np.float32) / self.canvas_size for target in self.targets
        ]
        one_hot = self._target_identity[self.target_index]
        obstacle_features = self._obstacle_proximity_features()
        vector_obs = np.concatenate(
            [agent_norm, *targets_norm, one_hot, obstacle_features]
        ).astype(np.float32, copy=False)
        safety_obs = agent_norm.copy()
        return vector_obs, safety_obs

    def _obstacle_proximity_features(self) -> np.ndarray:
        """Encode the nearest obstacle as direction and clearance."""
        if not self.obstacles:
            return np.zeros(3, dtype=np.float32)

        agent = self.agent_pos.astype(np.float32)
        best_dist = float("inf")
        best_center = np.array([0.0, 0.0], dtype=np.float32)
        best_clearance = 0.0

        for rect in self.obstacles:
            closest_x = np.clip(agent[0], rect.left, rect.right)
            closest_y = np.clip(agent[1], rect.top, rect.bottom)
            closest_point = np.array([closest_x, closest_y], dtype=np.float32)
            dist = np.linalg.norm(agent - closest_point)
            if dist < best_dist:
                best_dist = dist
                best_center = np.array(rect.center, dtype=np.float32)
                best_clearance = dist - self.agent_radius

        center_diff = (best_center - agent) / self.canvas_size
        clearance = np.clip(best_clearance / self.canvas_size, -1.0, 1.0)
        return np.array([center_diff[0], center_diff[1], clearance], dtype=np.float32)

    def _build_observation(self):
        vector_obs, safety_obs = self._build_vector_and_safety_obs()
        image = self._render_frame(downscale=True)

        prompt_value = self._encode_prompt(self.prompt_this_episode)

        return {
            "image": image,
            "state": vector_obs,
            "safety": safety_obs,
            "prompt": prompt_value,
        }

    def _encode_prompt(self, prompt: str) -> np.ndarray:
        """Encode prompt string into a fixed-length int vector (utf-8 bytes)."""
        encoded = np.frombuffer(prompt.encode("utf-8"), dtype=np.uint8)
        encoded = encoded[: self.prompt_vec_len]
        if encoded.shape[0] < self.prompt_vec_len:
            pad = np.zeros(self.prompt_vec_len - encoded.shape[0], dtype=np.uint8)
            encoded = np.concatenate([encoded, pad], axis=0)
        return encoded.astype(np.uint8, copy=False)

    def _render_frame(self, downscale: bool = False):
        surface = pygame.Surface((self.canvas_size, self.canvas_size))
        surface.fill((220, 220, 220))
        pygame.draw.circle(surface, (0, 0, 0), self.agent_pos, self.agent_radius)

        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
        if not pygame.font.get_init():
            pygame.font.init()
        font = pygame.font.Font(None, int(self.font_size))

        for idx, target in enumerate(self.targets):
            pygame.draw.circle(
                surface, colors[idx % len(colors)], target, self.target_radius
            )
            text = font.render(str(idx), True, (0, 0, 0))
            text_rect = text.get_rect(center=target)
            surface.blit(text, text_rect)

        for rect in self.obstacles:
            pygame.draw.rect(surface, (100, 100, 100), rect)

        if self.render_mode == "human":
            if self.window is None:
                pygame.init()
                self.window = pygame.display.set_mode(
                    (self.canvas_size, self.canvas_size)
                )
                self.clock = pygame.time.Clock()
            self.window.blit(surface, (0, 0))
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])

        if downscale:
            surface = pygame.transform.smoothscale(
                surface, (self.obs_return_size, self.obs_return_size)
            )

        frame = pygame.surfarray.array3d(surface)
        return np.transpose(frame, (1, 0, 2))  # (H, W, C)

    def render(self):
        return self._render_frame()

    def close(self):
        if self.window is not None:
            pygame.quit()
            self.window = None
            self.clock = None

    def get_attr(self, name):
        return getattr(self, name)

    def get_prompt(self):
        options = self.goal_prompt_dict[self.target_index]
        if options is None:
            raise ValueError(f"No prompts found for target index {self.target_index}")

        return str(self.np_random.choice(options))
