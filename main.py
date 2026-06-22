"""Run a FEARL environment with either the MLP, MiniFEARL, or MicroFEARL policy.

Examples:
    # MLP — pretrained playground
    python main.py --env playground --policy mlp --pretrained --episodes 10 --gif gifs/run.gif

    # MLP — trained pystretch checkpoint
    python main.py --env pystretch --policy mlp --checkpoint checkpoints/MLP_pystretch_s0.pth --episodes 10 --gif gifs/run.gif

    # MicroFEARL — pystretch
    python main.py --env pystretch --policy microfearl --checkpoint checkpoints/MicroFEARL_pystretch.pth --episodes 10 --gif gifs/run.gif

    # Random weights (sanity check)
    python main.py --env pystretch --policy mlp --episodes 5
"""

import argparse
import os
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore", category=UserWarning, module=r"pygame\.pkgdata")
warnings.filterwarnings(
    "ignore", category=UserWarning, message=r".*pkg_resources is deprecated.*"
)

from architecture.combo_fearl import ComboFEARL  # noqa: E402
from architecture.microfearl_drl_policy import MicroFEARLDRL  # noqa: E402
from architecture.microfearl_policy import MicroFEARL  # noqa: E402
from architecture.minifearl_policy import MiniFEARL  # noqa: E402
from architecture.mlp_policy import MLP  # noqa: E402
from utils.common import extract_success, obs_to_tensors  # noqa: E402
from utils.env_factory import create_environment  # noqa: E402
from utils.gif import save_episode_gif  # noqa: E402

CHECKPOINTS = {
    "mlp": {
        "playground": "checkpoints/MLP_playground_s099.pth",
    },
    "minifearl": {
        "playground": "checkpoints/MiniFEARL_playground_quick.pth",
    },
}


def _build_policy(args, obs_space, act_space):
    policy_name = args.policy
    root = os.path.dirname(os.path.abspath(__file__))

    ckpt_path = None
    if args.checkpoint:
        ckpt_path = os.path.join(root, args.checkpoint)
    elif args.pretrained:
        rel = CHECKPOINTS.get(policy_name, {}).get(args.env)
        if rel is None:
            raise ValueError(
                f"No default {policy_name} checkpoint for env '{args.env}'."
            )
        ckpt_path = os.path.join(root, rel)

    if policy_name == "combofearl":
        if ckpt_path is None:
            raise ValueError("--policy combofearl requires --checkpoint <bundle.pth>.")
        print(f"Loading ComboFEARL bundle: {ckpt_path}")
        policy = ComboFEARL.from_checkpoint(ckpt_path, obs_space, act_space)
        print("ComboFEARL loaded (classifier + MLP frozen).")
        return policy

    if policy_name == "microfearl":
        if ckpt_path is not None:
            print(f"Loading MicroFEARL checkpoint: {ckpt_path}")
            state_dict = torch.load(ckpt_path, map_location="cpu")
            cls = MicroFEARLDRL if "value_head.weight" in state_dict else MicroFEARL
            policy = cls(observation_space=obs_space, action_space=act_space)
            policy.load_state_dict(state_dict)
            print(f"{cls.__name__} checkpoint loaded.")
        else:
            policy = MicroFEARL(observation_space=obs_space, action_space=act_space)
            print("MicroFEARL: using random (untrained) weights.")
        return policy

    if policy_name == "smolvla":
        from architecture.smolvla_fearl import SmolVLAFEARL
        policy = SmolVLAFEARL(observation_space=obs_space, action_space=act_space)
        if ckpt_path is not None:
            print(f"Loading SmolVLAFEARL checkpoint: {ckpt_path}")
            state_dict = torch.load(ckpt_path, map_location="cpu")
            policy.load_state_dict(state_dict, strict=False)
            print("SmolVLAFEARL checkpoint loaded (strict=False — LoRA + heads only).")
        else:
            print("SmolVLAFEARL: random trunk/head weights, pretrained VLM backbone.")
        return policy

    if policy_name == "smolvla_combo":
        from architecture.smolvla_combo import SmolVLACombo
        smolvla_ckpt = args.smolvla_checkpoint
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if smolvla_ckpt is None:
            # Single bundled checkpoint
            if ckpt_path is None:
                raise ValueError("--policy smolvla_combo requires --checkpoint <bundle.pth>")
            print(f"  SmolVLACombo bundle : {ckpt_path}")
            policy = SmolVLACombo.from_checkpoint(ckpt_path, obs_space, act_space, device=device)
        else:
            # Two separate checkpoints
            if ckpt_path is None:
                raise ValueError("--policy smolvla_combo with --smolvla-checkpoint also needs --checkpoint <combofearl.pth>")
            print(f"  SmolVLA checkpoint  : {smolvla_ckpt}")
            print(f"  ComboFEARL bundle   : {ckpt_path}")
            policy = SmolVLACombo.from_checkpoints(
                smolvla_ckpt, ckpt_path, obs_space, act_space, device=device
            )
        return policy

    if policy_name == "minifearl":
        policy = MiniFEARL(observation_space=obs_space, action_space=act_space)
        if ckpt_path is not None:
            print(f"Loading MiniFEARL checkpoint: {ckpt_path}")
            policy.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
            print("MiniFEARL checkpoint loaded.")
        else:
            print("MiniFEARL: using random (untrained) weights.")
        return policy

    # --- MLP ---
    hidden_dim = 32
    state_dict = None
    if ckpt_path is not None:
        print(f"Loading MLP checkpoint: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location="cpu")
        hidden_dim = state_dict["action_head.0.bias"].shape[0]

    policy = MLP(
        observation_space=obs_space, action_space=act_space, hidden_dim=hidden_dim
    )
    if state_dict is not None:
        policy.load_state_dict(state_dict)
        print(f"MLP checkpoint loaded (hidden_dim={hidden_dim}).")
    else:
        print(f"MLP: using random (untrained) weights (hidden_dim={hidden_dim}).")
    return policy


def run(args):
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    env_name = args.env
    print(f"Creating environment: {env_name} ({args.num_envs} env(s))")
    env, _env_shapes = create_environment(
        env_name,
        num_envs=args.num_envs,
        render=args.render,
        use_obstacles=not args.no_obstacles,
    )

    obs_space = getattr(env, "single_observation_space", env.observation_space)
    act_space = getattr(env, "single_action_space", env.action_space)

    policy = _build_policy(args, obs_space, act_space)
    policy.eval()
    device = policy.device

    episodes_done = 0
    episodes_success = 0

    obs, _info = env.reset()
    print(f"\nRunning {args.episodes} episode(s)...\n")

    while episodes_done < args.episodes:
        obs_t = obs_to_tensors(obs, device)
        with torch.no_grad():
            actions = policy.forward(obs_t, deterministic=False)[0]

        obs, _reward, terminated, truncated, info = env.step(actions.cpu().numpy())

        terminated = np.asarray(terminated, dtype=bool).reshape(-1)
        truncated = np.asarray(truncated, dtype=bool).reshape(-1)
        done_mask = terminated | truncated

        if np.any(done_mask):
            success_mask = extract_success(info, done_mask)
            finished = min(int(np.sum(done_mask)), args.episodes - episodes_done)
            succeeded = min(int(np.sum(success_mask)), finished)
            episodes_done += finished
            episodes_success += succeeded
            rate = episodes_success / episodes_done * 100
            print(
                f"  Episodes: {episodes_done}/{args.episodes}  "
                f"Successes: {episodes_success}  Success rate: {rate:.1f}%"
            )

    env.close()
    final_rate = episodes_success / episodes_done * 100 if episodes_done > 0 else 0.0
    print(f"\n{'=' * 50}")
    print(f"Results over {episodes_done} episode(s):")
    print(f"  Successes : {episodes_success} / {episodes_done}")
    print(f"  Success rate: {final_rate:.1f}%")
    print(f"{'=' * 50}")

    if args.gif:
        save_episode_gif(
            env_name=env_name,
            policy=policy,
            device=device,
            gif_path=args.gif,
            n_episodes=args.episodes,
            gif_fps=args.gif_fps,
            use_obstacles=not args.no_obstacles,
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run FEARL environment with a choice of policy."
    )
    parser.add_argument(
        "--env",
        required=True,
        choices=["playground", "pystretch"],
        help="Environment to run.",
    )
    parser.add_argument(
        "--policy",
        default="mlp",
        choices=["mlp", "minifearl", "microfearl", "combofearl", "smolvla", "smolvla_combo"],
        help="Policy architecture (default: mlp).",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Load the default pretrained checkpoint.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to a .pth checkpoint file (overrides --pretrained).",
    )
    parser.add_argument(
        "--smolvla-checkpoint",
        default=None,
        dest="smolvla_checkpoint",
        help="SmolVLA .pth checkpoint (used with --policy smolvla_combo).",
    )
    parser.add_argument(
        "--render", action="store_true", help="Enable visual rendering."
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of episodes to run (default: 5).",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        dest="num_envs",
        help="Number of parallel environments (default: 1).",
    )
    parser.add_argument(
        "--gif", default=None, metavar="PATH", help="Save an episode GIF to this path."
    )
    parser.add_argument(
        "--gif-fps",
        type=int,
        default=20,
        dest="gif_fps",
        help="GIF frames per second (default: 20).",
    )
    parser.add_argument(
        "--no-obstacles",
        action="store_true",
        dest="no_obstacles",
        help="Disable obstacles (pystretch only).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (default: None).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
