import gymnasium as gym
import numpy as np

from environments.playground import Playground
from environments.pystretch_navigation import PyStretchNav, SinglePyStretchNav


class AsyncEnvWrapper:
    """Wraps gym.vector.AsyncVectorEnv to match our batched-env API.

    Normalises the info dict so that info["final_info"] is always a plain
    dict-of-arrays {"success": ndarray, "collision": ndarray}, matching the
    format returned by the internal batched envs (PyStretchNav).
    """

    def __init__(self, vec_env: gym.vector.AsyncVectorEnv, num_envs: int):
        self._env  = vec_env
        self.num_envs = num_envs
        self.single_observation_space = vec_env.single_observation_space
        self.single_action_space      = vec_env.single_action_space
        self.observation_space        = vec_env.observation_space
        self.action_space             = vec_env.action_space

    def reset(self, **kwargs):
        return self._env.reset(**kwargs)

    def step(self, actions):
        obs, reward, terminated, truncated, info = self._env.step(actions)
        info = self._normalise_info(info)
        return obs, reward, terminated, truncated, info

    def _normalise_info(self, info: dict) -> dict:
        # gymnasium AsyncVectorEnv (SAME_STEP) already puts
        # {"success": ndarray, "collision": ndarray, ...} in info["final_info"].
        return info

    def get_attr(self, name):
        return self._env.get_attr(name)

    def close(self):
        self._env.close()


def make_env(env_name, render_mode=None, *, num_envs=1, use_obstacles=True, dt=None,
             step_penalty=-0.0001, wrong_goal_penalty=0.0):
    if env_name == "playground":
        return Playground(render_mode=render_mode)
    if env_name == "pystretch":
        return PyStretchNav(num_envs=num_envs, render_mode=render_mode,
                            use_obstacles=use_obstacles, dt=dt,
                            step_penalty=step_penalty,
                            wrong_goal_penalty=wrong_goal_penalty)
    raise NotImplementedError(f"Environment '{env_name}' is not wired yet.")


def get_env_shapes(environments):
    return {
        "action_shape": getattr(environments, "single_action_space").n,
        "visual_observation_shape": environments.get_attr("visual_observation_space")[0].shape,
        "safety_observation_shape": environments.get_attr("safety_observation_space")[0].shape,
        "vector_observation_shape": environments.get_attr("vector_observation_space")[0].shape,
        "prompt_observation_shape": environments.get_attr("prompt_observation_space")[0].shape,
    }


def create_environment(env_name, num_envs, render, use_obstacles=True, async_envs=False,
                       dt=None, step_penalty=-0.0001, wrong_goal_penalty=0.0):
    supported_envs = {"playground", "pystretch"}
    if env_name not in supported_envs:
        raise ValueError(
            f"[ERROR] {env_name} is an invalid environment name! "
            f"(options: {sorted(supported_envs)})"
        )

    render_mode = "human" if render else None

    # Async path: spawn one SinglePyStretchNav per process for true CPU parallelism.
    if env_name == "pystretch" and async_envs and num_envs > 1:
        fns = [
            (lambda i: lambda: SinglePyStretchNav(use_obstacles=use_obstacles, dt=dt,
                                                  step_penalty=step_penalty,
                                                  wrong_goal_penalty=wrong_goal_penalty))(i)
            for i in range(num_envs)
        ]
        vec = gym.vector.AsyncVectorEnv(fns,
                                        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
        environments = AsyncEnvWrapper(vec, num_envs)
        return environments, {}  # env_shapes not needed by callers for this path

    if env_name == "pystretch":
        environments = make_env(env_name, render_mode=render_mode,
                                num_envs=num_envs, use_obstacles=use_obstacles, dt=dt,
                                step_penalty=step_penalty,
                                wrong_goal_penalty=wrong_goal_penalty)
    else:
        vector_env_cls = gym.vector.AsyncVectorEnv
        environments = vector_env_cls(
            [
                lambda rm=render_mode, name=env_name: make_env(name, render_mode=rm)
                for _ in range(num_envs)
            ],
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )

    return environments, get_env_shapes(environments)
