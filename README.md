# FEARL

Safe navigation with language grounding, runtime shielding, and formal verification.

The robot navigates a 2.5×1.8m arena toward one of three colour-coded targets, identified by a natural-language prompt. A suite of policy architectures is provided — from a simple MLP baseline to SmolVLM2-backed vision-language models — all compatible with the same training, evaluation, shielding, and verification pipeline.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Installation](#installation)
- [Architectures](#architectures)
- [Checkpoints](#checkpoints)
- [Training](#training)
- [Evaluation & Testing](#evaluation--testing)
- [Shielding](#shielding)
- [Formal Verification](#formal-verification)
- [Bundling Checkpoints](#bundling-checkpoints)
- [License](#license)

---

## Project Structure

```
FEARL/
├── architecture/           # Policy model definitions
│   ├── mlp_policy.py           # MLP baseline (state-only)
│   ├── microfearl_policy.py    # MicroFEARL: prompt encoder + Transformer (imitation learning)
│   ├── microfearl_drl_policy.py# MicroFEARLDRL: PPO variant with value head
│   ├── minifearl_policy.py     # MiniFEARL: mini-ViT + prompt (vision-language, Playground)
│   ├── combo_fearl.py          # ComboFEARL: prompt classifier + frozen MLP
│   ├── smolvla_fearl.py        # SmolVLAFEARL: SmolVLM2 + LoRA + action trunk
│   └── smolvla_combo.py        # SmolVLACombo: SmolVLM2 classifier + frozen MLP
├── DRL/                    # Reinforcement & imitation learning training scripts
│   ├── train_ppo.py            # PPO for MLP baseline
│   ├── train_ppo_microfearl.py # PPO for MicroFEARLDRL
│   ├── train_prompt_classifier.py # Supervised ComboFEARL classifier
│   ├── train_supervised_smolvla.py# Supervised SmolVLA goal-ID classifier
│   └── train_dagger_smolvla.py # DAgger: SmolVLAFEARL from ComboFEARL teacher
├── environments/           # Gymnasium-compatible environments
│   ├── pystretch_navigation.py # PyStretchNav (main env — lidar, 3 targets)
│   ├── playground.py           # Playground (simple 4-directional, debugging)
│   └── prompts/                # Goal prompt YAML files
├── shielding/              # Runtime action shielding
│   ├── shielded_eval.py        # Shielded evaluation (any policy)
│   ├── eval_smolvla_combo.py   # SmolVLACombo shielded vs unshielded comparison
│   ├── refine_requirements.py  # Data-driven requirements refinement
│   └── requirements.yaml       # Active safety rules (5 rules, 0.20 m collision threshold)
├── verifier/               # Formal verification via eProVe
│   ├── verifier.py             # Main verification script
│   └── scripts/                # eProVe abstract interpretation engine
├── utils/                  # Shared helpers
│   ├── bundle_smolvla_combo.py # Bundle SmolVLA + MLP into a single checkpoint
│   ├── checkpoints.py          # Checkpoint load/save utilities
│   ├── common.py               # Tensor/obs helpers
│   ├── console.py              # ANSI formatting
│   ├── env_factory.py          # Environment factory
│   └── gif.py                  # GIF generation from episodes
├── checkpoints/            # All model checkpoints
│   ├── ComboFEARL_pystretch.pth    # ComboFEARL bundle (classifier + MLP)
│   ├── SmolVLACombo_pystretch.pth  # SmolVLACombo bundle (SmolVLA + MLP)
│   ├── SmolVLAClassifier.pth       # Standalone SmolVLA goal-ID classifier
│   └── SmolVLAFEARL_dagger.pth     # SmolVLAFEARL trained with DAgger
├── archive/                # Archived checkpoints (Playground MLP, MiniFEARL)
├── gifs/                   # Output folder for saved episode GIFs
├── logs/                   # Training logs
├── main.py                 # Main evaluation entry point
└── train.py                # MiniFEARL / MicroFEARL imitation learning
```

---

## Installation

```bash
pip install torch numpy gymnasium pygame transformers peft pyyaml Pillow
```

> CUDA is strongly recommended for SmolVLAFEARL and SmolVLACombo.

---

## Architectures

| Model | Input | Method | Notes |
|---|---|---|---|
| **MLP** | 25-D state | PPO | Baseline, no language |
| **MicroFEARL** | prompt + safety | DAgger (IL) | Byte-level prompt encoder, no images |
| **MicroFEARLDRL** | prompt + safety | PPO | MicroFEARL with value head |
| **MiniFEARL** | image + prompt | DAgger (IL) | Mini-ViT, Playground only |
| **ComboFEARL** | prompt | Supervised | Prompt classifier + frozen MLP |
| **SmolVLAFEARL** | prompt | PPO / DAgger | SmolVLM2 backbone + LoRA |
| **SmolVLACombo** | prompt | Supervised | SmolVLM2 classifier + frozen MLP |

**Environments:**
- `pystretch` — PyStretchNav: 2.5×1.8m arena, 11-ray lidar, 3 colour targets, `Discrete(3)` actions (rotate-left, rotate-right, straight). The primary training/eval environment.
- `playground` — Simple 4-directional 2D grid, 3 target squares. Lightweight debugging.

---

## Training

All commands run from the repo root.

### Step 1 — MLP baseline (PPO)

```bash
python DRL/train_ppo.py \
  --env pystretch \
  --num-envs 48 \
  --total-steps 10000000 \
  --hidden-dim 256 \
  --save checkpoints/MLP_pystretch.pth
```

Checkpoint: `checkpoints/MLP_pystretch_s0.pth` (default)

---

### Step 2 — ComboFEARL (prompt classifier + frozen MLP)

Trains a lightweight `PromptGoalClassifier` from the 30-prompt YAML — no environment rollouts needed. Bundles classifier + pretrained MLP into a single checkpoint.

```bash
python DRL/train_prompt_classifier.py \
  --mlp-checkpoint checkpoints/MLP_pystretch.pth \
  --mlp-hidden-dim 256 \
  --save checkpoints/ComboFEARL_pystretch.pth
```

---

### Step 3 — MicroFEARL (prompt-only, DAgger from MLP)

```bash
# PyStretchNav (prompt + safety → action)
python train.py \
  --env pystretch \
  --mlp-checkpoint checkpoints/MLP_pystretch.pth \
  --dagger-episodes 5000 \
  --loss-type ce \
  --save checkpoints/MicroFEARL_pystretch.pth

# Playground (image + prompt → action, MiniFEARL architecture)
python train.py \
  --env playground \
  --mlp-checkpoint checkpoints/MLP_playground_s099.pth \
  --dagger-episodes 10000 \
  --loss-type kl \
  --save checkpoints/MiniFEARL_playground.pth
```

---

### Step 4 — MicroFEARLDRL (PPO, no teacher)

```bash
python DRL/train_ppo_microfearl.py \
  --env pystretch \
  --num-envs 16 \
  --total-steps 3000000 \
  --save checkpoints/MicroFEARL_pystretch_drl.pth
```

---

### Step 5 — SmolVLAFEARL

**Option A — Supervised goal-ID classifier** (no rollouts, trains in minutes):

```bash
python DRL/train_supervised_smolvla.py \
  --epochs 200 \
  --lr 3e-4 \
  --save checkpoints/SmolVLAClassifier.pth
```

Warm-start from a DAgger checkpoint:

```bash
python DRL/train_supervised_smolvla.py \
  --init-checkpoint checkpoints/SmolVLAFEARL_dagger.pth \
  --epochs 100 \
  --save checkpoints/SmolVLAClassifier.pth
```

**Option B — DAgger from ComboFEARL teacher** (full policy, requires GPU):

```bash
nohup python -u DRL/train_dagger_smolvla.py \
  --env pystretch \
  --teacher-checkpoint checkpoints/ComboFEARL_pystretch.pth \
  --dagger-episodes 2000 \
  --lambda-probe 0.3 --lambda-entropy 0.01 \
  --smolvla-model HuggingFaceTB/SmolVLM2-256M-Video-Instruct \
  --lora-r 8 --lora-alpha 16 --lora-dropout 0.05 \
  --vlm-proj-dim 16 --smolvla-hidden 256 \
  --save checkpoints/SmolVLAFEARL_dagger.pth \
  > logs/smolvla_dagger.log 2>&1 &
```

---

## Evaluation & Testing

All policies are evaluated with `main.py`. Use `--render` to open a live Pygame window, `--gif` to save an episode GIF.

```bash
# MLP
python main.py --env pystretch --policy mlp \
  --checkpoint checkpoints/MLP_pystretch.pth \
  --episodes 50

# MicroFEARL (IL or DRL checkpoint, auto-detected)
python main.py --env pystretch --policy microfearl \
  --checkpoint checkpoints/MicroFEARL_pystretch.pth \
  --episodes 50

# ComboFEARL
python main.py --env pystretch --policy combofearl \
  --checkpoint checkpoints/ComboFEARL_pystretch.pth \
  --episodes 50

# SmolVLAFEARL
python main.py --env pystretch --policy smolvla \
  --checkpoint checkpoints/SmolVLAFEARL_dagger.pth \
  --episodes 20

# SmolVLACombo (single bundle)
python main.py --env pystretch --policy smolvla_combo \
  --checkpoint checkpoints/SmolVLACombo_pystretch.pth \
  --episodes 20

# SmolVLACombo (two separate checkpoints)
python main.py --env pystretch --policy smolvla_combo \
  --checkpoint checkpoints/ComboFEARL_pystretch.pth \
  --smolvla-checkpoint checkpoints/SmolVLAClassifier.pth \
  --episodes 20

# Save a GIF
python main.py --env pystretch --policy combofearl \
  --checkpoint checkpoints/ComboFEARL_pystretch.pth \
  --episodes 5 --gif gifs/combo_run.gif --render
```

**Common flags:**

| Flag | Description |
|---|---|
| `--episodes N` | Number of episodes (default: 5) |
| `--render` | Open Pygame window |
| `--gif PATH` | Save episode GIF |
| `--no-obstacles` | Disable obstacles (PyStretchNav only) |
| `--seed N` | Random seed |

---

## Shielding

The shield intercepts unsafe actions before they are executed. On each step it checks the 20-D safety observation (position + lidar) against the rules in `shielding/requirements.yaml`. If the chosen action is blocked, the shield selects the safest permitted alternative by policy logit.

**Rules** (`shielding/requirements.yaml`): 5 active rules, each blocking `straight` when any front-cone lidar ray (lidar\_4–8, ±50° from centre) is within 0.20 m. Corner/wall-trap rules were removed after data-driven validation — they had 0 true positives in 300 episodes.

### Shielded evaluation

```bash
# Any policy — shielded
python shielding/shielded_eval.py \
  --env pystretch \
  --policy combofearl \
  --checkpoint checkpoints/ComboFEARL_pystretch.pth \
  --episodes 100

# SmolVLACombo — shielded vs unshielded comparison
python shielding/eval_smolvla_combo.py \
  --checkpoint checkpoints/SmolVLACombo_pystretch.pth \
  --episodes 100
```

### Refining requirements (data-driven)

Runs unshielded episodes, identifies which rules fire before collisions (true positives) vs. in safe trajectories (false positives), then tightens thresholds.

```bash
python shielding/refine_requirements.py \
  --checkpoint checkpoints/SmolVLACombo_pystretch.pth \
  --episodes 300 \
  --lookahead 15 \
  --output shielding/requirements_refined.yaml
```

Pass `--requirements shielding/requirements_refined.yaml` to any eval script to use the refined rules.

---

## Formal Verification

Uses [eProVe](verifier/scripts/eProVe.py) (abstract interpretation over hyper-rectangles) to bound the fraction of the 20-D safety-observation space for which the policy is provably safe, given the active shield rules.

```bash
# Any-goal certification (default — certifies safety for all 3 goal IDs simultaneously)
python verifier/verifier.py \
  --checkpoint checkpoints/ComboFEARL_pystretch.pth

# Per-goal certification (fix a single goal ID: 0, 1, or 2)
python verifier/verifier.py \
  --checkpoint checkpoints/ComboFEARL_pystretch.pth \
  --goal-id 1

# Use custom requirements
python verifier/verifier.py \
  --checkpoint checkpoints/ComboFEARL_pystretch.pth \
  --requirements shielding/requirements_refined.yaml
```

Pre-computed safe regions are stored in `verifier/areas/pystretch_anygoal_safe_regions.npy`.

---

## Bundling Checkpoints

`SmolVLACombo` requires both a SmolVLA classifier and a frozen MLP action head bundled together. After training both, run:

```bash
python utils/bundle_smolvla_combo.py
```

Input:
- `checkpoints/SmolVLAClassifier.pth` — SmolVLA goal-ID classifier
- `checkpoints/ComboFEARL_pystretch.pth` — ComboFEARL bundle (action head extracted from here)

Output: `checkpoints/SmolVLACombo_pystretch.pth`

---

## License

Released under the [MIT License](LICENSE).
