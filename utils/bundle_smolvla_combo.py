"""Bundle SmolVLA DAgger weights + ComboFEARL action_head into one checkpoint.

Usage (run from repo root):
    python utils/bundle_smolvla_combo.py

Output: checkpoints/SmolVLACombo_pystretch.pth
"""

import torch

SMOLVLA_CKPT = "checkpoints/SmolVLAClassifier.pth"
COMBOFEARL_CKPT = "checkpoints/ComboFEARL_pystretch.pth"
OUTPUT = "checkpoints/SmolVLACombo_pystretch.pth"
SMOLVLA_MODEL = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
VLM_PROJ_DIM = 16

smolvla_state = torch.load(SMOLVLA_CKPT, map_location="cpu")
combo_bundle = torch.load(COMBOFEARL_CKPT, map_location="cpu")

mlp_state = combo_bundle["mlp"]
action_head_state = {
    k[len("action_head.") :]: v
    for k, v in mlp_state.items()
    if k.startswith("action_head.")
}

bundle = {
    "smolvla": smolvla_state,
    "action_head": action_head_state,
    "smolvla_model": SMOLVLA_MODEL,
    "vlm_proj_dim": VLM_PROJ_DIM,
}

torch.save(bundle, OUTPUT)
print(f"Saved {OUTPUT}")
print(f"  smolvla keys : {len(smolvla_state)}")
print(f"  action_head keys : {len(action_head_state)}")
