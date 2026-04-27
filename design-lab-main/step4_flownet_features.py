"""
Step 4: Extract optical flow / motion features using FlowNetS.

FlowNet → (1024,) motion feature (mean-pooled over frame pairs & spatial dims)

Requirements:
    git clone https://github.com/ClementPinard/FlowNetPytorch.git
    pip install -r FlowNetPytorch/requirements.txt
"""

import sys
import torch
import torchvision.transforms as T
import numpy as np

# ── Device ────────────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"

transform_flow = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
])


def load_flownet():
    """Load FlowNetS with random weights (no pretrained available via pip)."""
    sys.path.insert(0, "FlowNetPytorch")
    from models.FlowNetS import FlowNetS
    return FlowNetS().to(device).eval()


def get_flownet_feat(frames: list, model=None) -> np.ndarray:
    """
    Extract motion features from consecutive frame pairs using FlowNetS encoder.

    Args:
        frames: List of PIL Images (sequential frames).
        model: Loaded FlowNetS model (loaded fresh if None).

    Returns:
        numpy array of shape (1024,) — mean over all frame pairs.
    """
    if model is None:
        model = load_flownet()

    motion_feats = []

    with torch.no_grad():
        for i in range(len(frames) - 1):
            img1 = transform_flow(frames[i])    # (3, 224, 224)
            img2 = transform_flow(frames[i + 1])

            # Concatenate along channel dim → (6, 224, 224) → (1, 6, 224, 224)
            pair = torch.cat([img1, img2], dim=0).unsqueeze(0).to(device)

            # Forward through FlowNetS encoder layers
            x = model.conv1(pair)
            x = model.conv2(x)
            x = model.conv3(x);   x = model.conv3_1(x)
            x = model.conv4(x);   x = model.conv4_1(x)
            x = model.conv5(x);   x = model.conv5_1(x)
            x = model.conv6(x);   x = model.conv6_1(x)  # deepest feature

            motion_feats.append(x.mean(dim=[2, 3]).squeeze().cpu().numpy())

    return np.array(motion_feats).mean(axis=0)
