"""
Step 3: Extract visual features using ResNet50 and I3D.

ResNet50 → (2048,) appearance feature (mean-pooled over frames)
I3D      → (1024,) spatiotemporal feature (mean-pooled over time & space)

Requirements:
    pip install torch torchvision
    git clone https://github.com/piergiaj/pytorch-i3d
    wget https://github.com/piergiaj/pytorch-i3d/raw/master/models/rgb_imagenet.pt
"""

import sys
import torch
import torchvision.models as models
import torchvision.transforms as T
import numpy as np

# ── Device ────────────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"

# ── Transforms ────────────────────────────────────────────────────────────────
transform_resnet = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

transform_i3d = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
])


def load_resnet50():
    """Load ResNet50 with classification head removed."""
    resnet = models.resnet50(pretrained=True)
    resnet = torch.nn.Sequential(*list(resnet.children())[:-1])
    return resnet.to(device).eval()


def load_i3d(weights_path: str = "rgb_imagenet.pt"):
    """
    Load pretrained I3D model.

    Args:
        weights_path: Path to rgb_imagenet.pt weights file.
    """
    sys.path.append("pytorch-i3d")
    from pytorch_i3d import InceptionI3d
    i3d = InceptionI3d(400, in_channels=3)
    i3d.load_state_dict(torch.load(weights_path, map_location=device))
    return i3d.to(device).eval()


def get_resnet_feat(frames: list, model=None) -> np.ndarray:
    """
    Extract ResNet50 appearance features, averaged over all frames.

    Args:
        frames: List of PIL Images.
        model: Loaded ResNet50 model (loaded fresh if None).

    Returns:
        numpy array of shape (2048,)
    """
    if model is None:
        model = load_resnet50()

    feats = []
    with torch.no_grad():
        for img in frames:
            t = transform_resnet(img).unsqueeze(0).to(device)
            feats.append(model(t).squeeze().cpu().numpy())

    return np.array(feats).mean(axis=0)


def get_i3d_feat(frames: list, model=None) -> np.ndarray:
    """
    Extract I3D spatiotemporal features from a sequence of frames.

    Args:
        frames: List of PIL Images.
        model: Loaded I3D model (loaded fresh if None).

    Returns:
        numpy array of shape (1024,)
    """
    if model is None:
        model = load_i3d()

    tensors = [(transform_i3d(img) * 2 - 1) for img in frames]
    video = torch.stack(tensors, dim=1).unsqueeze(0).to(device)  # (1, 3, T, H, W)

    with torch.no_grad():
        raw = model.extract_features(video)

    return raw.mean(dim=[2, 3, 4]).squeeze().cpu().numpy()
