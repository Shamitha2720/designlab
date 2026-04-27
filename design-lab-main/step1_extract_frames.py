"""
Step 1: Extract uniformly sampled frames from a video.
Usage: Called as a helper or run standalone for testing.
"""

import cv2
import numpy as np
from PIL import Image


def extract_frames(video_path: str, num_frames: int = 64) -> list:
    """
    Extract `num_frames` uniformly sampled frames from a video.

    Args:
        video_path: Path to the input video file.
        num_frames: Number of frames to sample.

    Returns:
        List of PIL Images in RGB format.
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total == 0:
        cap.release()
        return []

    indices = set(np.linspace(0, total - 1, num_frames).astype(int))
    frames, fid = [], 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if fid in indices:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        fid += 1

    cap.release()
    return frames


if __name__ == "__main__":
    import sys
    video_path = sys.argv[1] if len(sys.argv) > 1 else "input_video.mp4"
    frames = extract_frames(video_path)
    print(f"Extracted {len(frames)} frames from: {video_path}")
