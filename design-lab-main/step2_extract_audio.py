"""
Step 2: Extract mono 16kHz audio from a video using ffmpeg.
Usage: Called as a helper or run standalone for testing.
"""

import os
import sys


def extract_audio(video_path: str, audio_path: str) -> None:
    """
    Extract audio from video as a mono 16kHz WAV file.

    Args:
        video_path: Path to the input video file.
        audio_path: Path to save the output .wav file.
    """
    os.system(
        f'ffmpeg -y -i "{video_path}" -ac 1 -ar 16000 "{audio_path}" -loglevel quiet'
    )


if __name__ == "__main__":
    video_path = sys.argv[1] if len(sys.argv) > 1 else "input_video.mp4"
    audio_path = sys.argv[2] if len(sys.argv) > 2 else "audio.wav"
    extract_audio(video_path, audio_path)
    print(f"Audio saved to: {audio_path}")
