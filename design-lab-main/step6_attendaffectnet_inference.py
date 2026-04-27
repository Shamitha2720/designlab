"""
step6_attendaffectnet_inference.py

Run pretrained AttendAffectNet models on the feature folders produced by this
repository, save one prediction CSV per model, and optionally create KDE plots.

Example, Google Colab:
    python step6_attendaffectnet_inference.py \
        --attendaffectnet-path /content/AttendAffectNet \
        --features-root /content/drive/MyDrive/features \
        --predictions-root /content/drive/MyDrive/predictions \
        --plots-root /content/drive/MyDrive/plots \
        --plot

Before running, clone AttendAffectNet and make sure its trained_models folder
contains the pretrained .pth files:
    git clone https://github.com/ivyha010/AttendAffectNet.git /content/AttendAffectNet
"""

from __future__ import annotations

import argparse
import collections
import collections.abc
import glob
import importlib
import os
import shutil
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import gaussian_kde
from torch.utils.data import Dataset


REQUIRED_FEATURE_FILES = {
    "resnet": "resnet50_sample.h5",
    "i3d": "i3d_sample.h5",
    "flownet": "flownet_sample.h5",
    "vggish": "vggish_sample.h5",
    "emobase": "emobase_sample.h5",
}

MODEL_ALIASES = {
    "model_Feature_AAN_correct_audio_video_pooling": [
        "model_Feature_AAN_correct_audio_video_pooling",
        "model_1_audio_video_pooling",
        "model_1_correct_5_words_pooling",
    ],
    "model_Feature_AAN_only_audio_Pooling": [
        "model_Feature_AAN_only_audio_Pooling",
        "model_1_only_audio_Pooling",
    ],
    "model_Feature_AAN_only_video_Pooling": [
        "model_Feature_AAN_only_video_Pooling",
        "model_1_only_video_Pooling",
    ],
}

PALETTE = [
    "#5C6BC0",
    "#26A69A",
    "#EF5350",
    "#AB47BC",
    "#FF7043",
    "#66BB6A",
    "#FFA726",
    "#EC407A",
    "#29B6F6",
    "#8D6E63",
    "#D4E157",
    "#42A5F5",
]


class FeatureDataset(Dataset):
    """Dataset for folders containing this repo's five preprocessed .h5 files."""

    def __init__(self, video_dirs: list[Path], features_root: Path) -> None:
        self.video_dirs = video_dirs
        self.features_root = features_root

    def __len__(self) -> int:
        return len(self.video_dirs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        video_dir = self.video_dirs[idx]

        def load_feature(key: str) -> torch.Tensor:
            feature_path = video_dir / REQUIRED_FEATURE_FILES[key]
            with h5py.File(feature_path, "r") as h5_file:
                data = np.asarray(h5_file["data"][:], dtype=np.float32)
            return torch.tensor(data.reshape(-1), dtype=torch.float32)

        return {
            "resnet": load_feature("resnet"),
            "i3d": load_feature("i3d"),
            "flownet": load_feature("flownet"),
            "vggish": load_feature("vggish"),
            "emobase": load_feature("emobase"),
            "path": str(video_dir),
            "video": str(video_dir.relative_to(self.features_root)),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AttendAffectNet pretrained models on extracted .h5 features."
    )
    parser.add_argument(
        "--attendaffectnet-path",
        default="/content/AttendAffectNet",
        help="Path to the cloned AttendAffectNet repository.",
    )
    parser.add_argument(
        "--features-root",
        default="/content/drive/MyDrive/features",
        help="Root folder containing preprocessed feature folders.",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Folder containing .pth files. Defaults to <attendaffectnet-path>/trained_models.",
    )
    parser.add_argument(
        "--predictions-root",
        default="/content/predictions",
        help="Output folder for prediction CSV files.",
    )
    parser.add_argument(
        "--copy-predictions-to",
        default=None,
        help="Optional extra folder to copy prediction CSVs into, for example Google Drive.",
    )
    parser.add_argument(
        "--plots-root",
        default="/content/plots",
        help="Output folder for distribution plots when --plot is enabled.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Create valence/arousal KDE distribution plots after inference.",
    )
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Only create plots from existing prediction CSVs.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use for inference.",
    )
    parser.add_argument(
        "--valence-keywords",
        nargs="*",
        default=["valence", "val"],
        help="Filename keywords used to identify valence prediction CSVs.",
    )
    parser.add_argument(
        "--arousal-keywords",
        nargs="*",
        default=["arousal", "aro"],
        help="Filename keywords used to identify arousal prediction CSVs.",
    )
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return torch.device(name)


def patch_collections_for_old_pickles() -> None:
    """Allow older torch pickle files to load under Python 3.10+."""
    collections.Mapping = collections.abc.Mapping
    collections.Container = collections.abc.Container


def register_model_aliases(attendaffectnet_path: Path) -> None:
    test_path = attendaffectnet_path / "test"
    if not test_path.exists():
        raise FileNotFoundError(
            f"Cannot find AttendAffectNet test folder: {test_path}. "
            "Clone https://github.com/ivyha010/AttendAffectNet first."
        )

    sys.path.insert(0, str(test_path))
    for current_module, aliases in MODEL_ALIASES.items():
        module = importlib.import_module(current_module)
        for alias in aliases:
            sys.modules[alias] = module


def find_preprocessed_video_dirs(features_root: Path) -> list[Path]:
    required = set(REQUIRED_FEATURE_FILES.values())
    video_dirs: list[Path] = []

    for root, _, files in os.walk(features_root):
        if required.issubset(set(files)):
            video_dirs.append(Path(root))

    return sorted(video_dirs)


def make_model_inputs(
    sample: dict[str, torch.Tensor | str], model_name: str, device: torch.device
) -> list[torch.Tensor]:
    tensors = {
        key: sample[key].unsqueeze(0).unsqueeze(0).to(device)  # type: ignore[union-attr]
        for key in REQUIRED_FEATURE_FILES
    }

    name = model_name.lower()
    if "only_audio" in name:
        return [tensors["vggish"], tensors["emobase"]]
    if "only_video" in name:
        return [tensors["resnet"], tensors["i3d"], tensors["flownet"]]
    return [
        tensors["resnet"],
        tensors["i3d"],
        tensors["flownet"],
        tensors["vggish"],
        tensors["emobase"],
    ]


def run_inference(
    attendaffectnet_path: Path,
    features_root: Path,
    model_dir: Path,
    predictions_root: Path,
    device: torch.device,
) -> None:
    patch_collections_for_old_pickles()
    register_model_aliases(attendaffectnet_path)

    predictions_root.mkdir(parents=True, exist_ok=True)

    video_dirs = find_preprocessed_video_dirs(features_root)
    if not video_dirs:
        raise FileNotFoundError(
            f"No complete feature folders found under {features_root}. "
            f"Expected files: {', '.join(REQUIRED_FEATURE_FILES.values())}"
        )

    dataset = FeatureDataset(video_dirs, features_root)
    print(f"Device: {device}")
    print(f"Found {len(dataset)} preprocessed video folder(s).")

    model_files = sorted(model_dir.glob("*.pth"))
    if not model_files:
        raise FileNotFoundError(f"No .pth model files found in {model_dir}")

    for model_file in model_files:
        model_name = model_file.name
        print(f"\n{'=' * 60}")
        print(f"Model: {model_name}")
        print(f"{'=' * 60}")

        try:
            model = torch.load(model_file, map_location=device, weights_only=False)
            model.to(device)
            model.eval()
            print("  Loaded")
        except Exception as exc:
            print(f"  Could not load: {exc}")
            continue

        results: list[tuple[str, float]] = []
        failed = 0

        with torch.no_grad():
            for idx, sample in enumerate(dataset):
                video_name = str(sample["video"])

                try:
                    inputs = make_model_inputs(sample, model_name, device)
                    prediction = model(*inputs)
                    pred_value = float(prediction.squeeze().detach().cpu().numpy().reshape(-1)[0])
                    results.append((video_name, pred_value))
                except Exception as exc:
                    failed += 1
                    if failed <= 3:
                        print(f"  Failed [{video_name}]: {exc}")
                    continue

                if idx == 0 or (idx + 1) % 100 == 0:
                    print(f"  [{idx + 1}/{len(dataset)}] {video_name} -> {pred_value:.4f}")

        print(f"\n  Succeeded: {len(results)} | Failed: {failed}")
        if not results:
            print("  No predictions; skipping CSV.")
            continue

        predictions = pd.DataFrame(results, columns=["video", "prediction"])
        out_csv = predictions_root / f"{model_file.stem}_predictions.csv"
        predictions.to_csv(out_csv, index=False)
        print(f"  Saved: {out_csv}")
        print(
            "  Range: "
            f"[{predictions['prediction'].min():.4f}, {predictions['prediction'].max():.4f}]"
        )


def copy_predictions(predictions_root: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for csv_path in predictions_root.glob("*.csv"):
        shutil.copy2(csv_path, destination / csv_path.name)
    print(f"\nPrediction CSVs copied to: {destination}")


def infer_movie_name(video_path: str) -> str:
    normalized = Path(video_path)
    if len(normalized.parts) > 1:
        return normalized.parts[0]
    return video_path.split("_")[0]


def split_valence_arousal_frames(
    csv_files: list[Path], valence_keywords: list[str], arousal_keywords: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    valence_frames = []
    arousal_frames = []

    for csv_path in csv_files:
        filename = csv_path.name.lower()
        frame = pd.read_csv(csv_path)

        if "video" not in frame.columns:
            print(f"  Skipping {csv_path.name}: no 'video' column")
            continue

        frame["movie"] = frame["video"].apply(infer_movie_name)
        is_valence = any(keyword.lower() in filename for keyword in valence_keywords)
        is_arousal = any(keyword.lower() in filename for keyword in arousal_keywords)

        if {"valence", "arousal"}.issubset(frame.columns):
            valence_frames.append(frame[["movie", "valence"]].rename(columns={"valence": "value"}))
            arousal_frames.append(frame[["movie", "arousal"]].rename(columns={"arousal": "value"}))
            print(f"  {csv_path.name}: valence and arousal columns found")
        elif is_valence and "prediction" in frame.columns:
            valence_frames.append(
                frame[["movie", "prediction"]].rename(columns={"prediction": "value"})
            )
            print(f"  {csv_path.name}: tagged as valence")
        elif is_arousal and "prediction" in frame.columns:
            arousal_frames.append(
                frame[["movie", "prediction"]].rename(columns={"prediction": "value"})
            )
            print(f"  {csv_path.name}: tagged as arousal")
        elif "prediction" in frame.columns:
            valence_frames.append(
                frame[["movie", "prediction"]].rename(columns={"prediction": "value"})
            )
            print(f"  {csv_path.name}: no keyword match, treating as valence")

    valence = pd.concat(valence_frames, ignore_index=True) if valence_frames else pd.DataFrame()
    arousal = pd.concat(arousal_frames, ignore_index=True) if arousal_frames else pd.DataFrame()
    return valence, arousal


def get_color(index: int) -> str:
    return PALETTE[index % len(PALETTE)]


def plot_distributions(data: pd.DataFrame, label: str, plots_root: Path, color_offset: int = 0) -> None:
    if data.empty:
        print(f"No data for {label}; skipping plots.")
        return

    plots_root.mkdir(parents=True, exist_ok=True)
    movies = sorted(data["movie"].dropna().unique())
    print(f"\n{label.upper()} movies: {movies}")

    for index, movie in enumerate(movies):
        values = data.loc[data["movie"] == movie, "value"].dropna()
        if len(values) < 3:
            print(f"  {movie}: too few clips ({len(values)}), skipping")
            continue

        color = get_color(index + color_offset)
        x_axis = np.linspace(values.min() - 0.1, values.max() + 0.1, 500)

        try:
            y_axis = gaussian_kde(values, bw_method="scott")(x_axis)
        except Exception as exc:
            print(f"  KDE failed for {movie}: {exc}")
            continue

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(
            f"{movie.replace('_', ' ').title()} - {label} distribution",
            fontsize=15,
            fontweight="bold",
            y=1.02,
        )

        axes[0].fill_between(x_axis, y_axis, alpha=0.25, color=color)
        axes[0].plot(x_axis, y_axis, color=color, linewidth=2.2)
        axes[0].scatter(values, np.zeros_like(values) - 0.002, color=color, alpha=0.5, s=18)
        axes[0].set_xlabel(label)
        axes[0].set_ylabel("Probability density")
        axes[0].set_title("KDE distribution")
        axes[0].spines[["top", "right"]].set_visible(False)
        axes[0].set_xlim(x_axis[0], x_axis[-1])

        bins = max(8, min(30, len(values) // 3))
        axes[1].hist(values, bins=bins, density=True, color=color, alpha=0.35)
        axes[1].plot(x_axis, y_axis, color=color, linewidth=2.2)
        axes[1].set_xlabel(label)
        axes[1].set_ylabel("Density")
        axes[1].set_title("Histogram + KDE")
        axes[1].spines[["top", "right"]].set_visible(False)
        axes[1].text(
            0.97,
            0.97,
            (
                f"n = {len(values)}\n"
                f"mean = {values.mean():.3f}\n"
                f"std = {values.std():.3f}\n"
                f"min = {values.min():.3f}\n"
                f"max = {values.max():.3f}"
            ),
            transform=axes[1].transAxes,
            fontsize=9,
            va="top",
            ha="right",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.85},
        )

        plt.tight_layout()
        safe_movie = movie.replace("/", "_").replace("\\", "_")
        out_path = plots_root / f"{safe_movie}_{label.lower()}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out_path}")

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.set_title(f"All movies - {label} probability distributions", fontsize=14, fontweight="bold")

    x_axis = np.linspace(data["value"].min() - 0.1, data["value"].max() + 0.1, 600)
    for index, movie in enumerate(movies):
        values = data.loc[data["movie"] == movie, "value"].dropna()
        if len(values) < 3:
            continue
        color = get_color(index + color_offset)
        try:
            y_axis = gaussian_kde(values, bw_method="scott")(x_axis)
        except Exception:
            continue
        ax.fill_between(x_axis, y_axis, alpha=0.12, color=color)
        ax.plot(x_axis, y_axis, color=color, linewidth=2, label=f"{movie} (n={len(values)})")

    ax.set_xlabel(label)
    ax.set_ylabel("Probability density")
    ax.legend(fontsize=9, loc="upper right", framealpha=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    combined_path = plots_root / f"ALL_MOVIES_{label.lower()}.png"
    plt.savefig(combined_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Combined plot saved: {combined_path}")


def create_plots(
    predictions_root: Path,
    plots_root: Path,
    valence_keywords: list[str],
    arousal_keywords: list[str],
) -> None:
    csv_files = sorted(predictions_root.glob("*.csv"))
    print(f"\nFound {len(csv_files)} CSV file(s) in {predictions_root}")
    if not csv_files:
        return

    valence, arousal = split_valence_arousal_frames(csv_files, valence_keywords, arousal_keywords)
    print(f"Valence rows: {len(valence)}")
    print(f"Arousal rows: {len(arousal)}")

    plot_distributions(valence, "Valence", plots_root, color_offset=0)
    plot_distributions(arousal, "Arousal", plots_root, color_offset=6)


def main() -> None:
    args = parse_args()

    attendaffectnet_path = Path(args.attendaffectnet_path).expanduser().resolve()
    features_root = Path(args.features_root).expanduser().resolve()
    model_dir = (
        Path(args.model_dir).expanduser().resolve()
        if args.model_dir
        else attendaffectnet_path / "trained_models"
    )
    predictions_root = Path(args.predictions_root).expanduser().resolve()
    plots_root = Path(args.plots_root).expanduser().resolve()
    device = choose_device(args.device)

    if not args.skip_inference:
        run_inference(attendaffectnet_path, features_root, model_dir, predictions_root, device)

    if args.copy_predictions_to:
        copy_predictions(predictions_root, Path(args.copy_predictions_to).expanduser().resolve())

    if args.plot:
        create_plots(
            predictions_root,
            plots_root,
            args.valence_keywords,
            args.arousal_keywords,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
