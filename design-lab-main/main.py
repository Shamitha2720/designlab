"""
main.py — Multimodal Emotion Feature Extraction Pipeline

Processes all videos in a Google Drive folder and saves per-video .h5 feature files.

Output structure:
    features/
    └── <subfolder>/
        └── <video_name>/
            ├── resnet50_sample.h5   # (2048,)
            ├── i3d_sample.h5        # (1024,)
            ├── flownet_sample.h5    # (1024,)
            ├── vggish_sample.h5     # (128,)
            └── emobase_sample.h5    # (1582,)

Usage (Google Colab):
    !python main.py
"""

import os
import glob
import h5py
import argparse
import numpy as np
from tqdm import tqdm

# ── Local module imports ───────────────────────────────────────────────────────
from step1_extract_frames import extract_frames
from step2_extract_audio import extract_audio
from step3_visual_features import load_resnet50, load_i3d, get_resnet_feat, get_i3d_feat
from step4_flownet_features import load_flownet, get_flownet_feat
from step5_audio_features import load_vggish, get_vggish_feat, get_opensmile_feat

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_INPUT_ROOT = "/content/drive/MyDrive/emotion_videos"
DEFAULT_OUTPUT_ROOT = "/content/features"
DEFAULT_NUM_FRAMES = 64
DEFAULT_OPENSMILE_ROOT = "/content/opensmile"

EXPECTED_FILES = [
    "resnet50_sample.h5",
    "i3d_sample.h5",
    "flownet_sample.h5",
    "vggish_sample.h5",
    "emobase_sample.h5",
]


def find_videos(folder: str) -> list:
    exts = ["*.mp4", "*.avi", "*.mov", "*.mkv"]
    paths = []
    for ext in exts:
        paths += glob.glob(f"{folder}/**/{ext}", recursive=True)
    return sorted(paths)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract multimodal .h5 features from videos."
    )
    parser.add_argument(
        "--input-root",
        default=DEFAULT_INPUT_ROOT,
        help="Folder containing input videos. Subfolders are preserved in output.",
    )
    parser.add_argument(
        "--output-root",
        default=DEFAULT_OUTPUT_ROOT,
        help="Folder where extracted feature folders will be saved.",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=DEFAULT_NUM_FRAMES,
        help="Number of uniformly sampled frames per video.",
    )
    parser.add_argument(
        "--opensmile-root",
        default=DEFAULT_OPENSMILE_ROOT,
        help="OpenSMILE source/build folder.",
    )
    return parser.parse_args()


def build_opensmile(opensmile_root: str):
    """Build OpenSMILE from source if not already built."""
    binary = os.path.join(opensmile_root, "build/progsrc/smilextract/SMILExtract")
    if not os.path.exists(binary):
        print("Building OpenSMILE (one-time setup)...")
        os.system("apt-get -qq install -y build-essential cmake libasound2-dev libpulse-dev libfftw3-dev")
        os.system(f'git clone https://github.com/audeering/opensmile.git "{opensmile_root}"')
        os.system(
            f'cd "{opensmile_root}" && mkdir -p build && '
            "cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j4"
        )
        print("OpenSMILE built!")


def main():
    args = parse_args()
    input_root = args.input_root
    output_root = args.output_root
    num_frames = args.num_frames
    opensmile_root = args.opensmile_root
    opensmile_bin = os.path.join(opensmile_root, "build/progsrc/smilextract/SMILExtract")
    opensmile_conf = os.path.join(opensmile_root, "config/is09-13/IS10_paraling.conf")

    os.makedirs(output_root, exist_ok=True)

    # ── Load all models once ──────────────────────────────────────────────────
    print("Loading models...")
    resnet  = load_resnet50()
    i3d     = load_i3d()
    flownet = load_flownet()
    vggish  = load_vggish()
    build_opensmile(opensmile_root)
    print("All models ready.\n")

    # ── Find videos ───────────────────────────────────────────────────────────
    video_paths = find_videos(input_root)
    print(f"Found {len(video_paths)} video(s).\n")

    # ── Process each video ────────────────────────────────────────────────────
    for video_path in tqdm(video_paths, desc="Videos"):
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        subfolder  = os.path.basename(os.path.dirname(video_path))
        out_dir    = os.path.join(output_root, subfolder, video_name)
        os.makedirs(out_dir, exist_ok=True)

        # Skip if already processed
        if all(os.path.exists(os.path.join(out_dir, f)) for f in EXPECTED_FILES):
            print(f"  Skipping {subfolder}/{video_name} (already done)")
            continue

        print(f"\n{'='*55}")
        print(f"Processing: {subfolder}/{video_name}")
        print(f"{'='*55}")

        # Frames
        frames = extract_frames(video_path, num_frames=num_frames)
        if not frames:
            print("  WARNING: no frames extracted, skipping.")
            continue

        # Audio
        audio_path = os.path.join(out_dir, "audio.wav")
        extract_audio(video_path, audio_path)

        # 1 · ResNet50
        print("  [1/5] ResNet50 ...", end=" ", flush=True)
        feat = get_resnet_feat(frames, model=resnet)
        with h5py.File(os.path.join(out_dir, "resnet50_sample.h5"), "w") as f:
            f.create_dataset("data", data=feat)
        print(f"✓  shape={feat.shape}")

        # 2 · I3D
        print("  [2/5] I3D      ...", end=" ", flush=True)
        feat = get_i3d_feat(frames, model=i3d)
        with h5py.File(os.path.join(out_dir, "i3d_sample.h5"), "w") as f:
            f.create_dataset("data", data=feat)
        print(f"✓  shape={feat.shape}")

        # 3 · FlowNet
        print("  [3/5] FlowNet  ...", end=" ", flush=True)
        feat = get_flownet_feat(frames, model=flownet)
        with h5py.File(os.path.join(out_dir, "flownet_sample.h5"), "w") as f:
            f.create_dataset("data", data=feat)
        print(f"✓  shape={feat.shape}")

        # 4 · VGGish
        print("  [4/5] VGGish   ...", end=" ", flush=True)
        feat = get_vggish_feat(audio_path, model=vggish)
        with h5py.File(os.path.join(out_dir, "vggish_sample.h5"), "w") as f:
            f.create_dataset("data", data=feat)
        print(f"✓  shape={feat.shape}")

        # 5 · OpenSMILE
        print("  [5/5] OpenSMILE...", end=" ", flush=True)
        csv_path = os.path.join(out_dir, "emobase.csv")
        feat = get_opensmile_feat(audio_path, csv_path, opensmile_bin, opensmile_conf)
        with h5py.File(os.path.join(out_dir, "emobase_sample.h5"), "w") as f:
            f.create_dataset("data", data=feat)
        print(f"✓  shape={feat.shape}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n✅ All videos processed!")
    print(f"Features saved to: {output_root}\n")
    print("=== OUTPUT SUMMARY ===")
    for h5f in sorted(glob.glob(f"{output_root}/**/*.h5", recursive=True)):
        with h5py.File(h5f, "r") as f:
            shape = f["data"].shape
        rel = h5f.replace(output_root + "/", "")
        print(f"  {rel}: {shape}")


if __name__ == "__main__":
    main()
