"""
Step 5: Extract audio features using VGGish and OpenSMILE (IS10 config).

VGGish    → (128,)  deep audio embedding (mean-pooled over patches)
OpenSMILE → (1582,) hand-crafted paralinguistic features (IS10_paraling)

Requirements:
    pip install torchvggish
    # Build OpenSMILE from source:
    #   git clone https://github.com/audeering/opensmile.git
    #   cd opensmile && mkdir build && cd build && cmake .. && make -j4
"""

import os
import torch
import numpy as np

OPENSMILE_BIN = "/content/opensmile/build/progsrc/smilextract/SMILExtract"
OPENSMILE_CONF = "/content/opensmile/config/is09-13/IS10_paraling.conf"


# ── VGGish ────────────────────────────────────────────────────────────────────

def load_vggish():
    """Load pretrained VGGish model."""
    from torchvggish import vggish
    return vggish().to("cpu").eval()


def get_vggish_feat(audio_path: str, model=None) -> np.ndarray:
    """
    Extract VGGish audio embeddings, averaged over all 0.96s patches.

    Args:
        audio_path: Path to a mono 16kHz .wav file.
        model: Loaded VGGish model (loaded fresh if None).

    Returns:
        numpy array of shape (128,)
    """
    if model is None:
        model = load_vggish()

    try:
        from torchvggish import vggish_input
        examples = vggish_input.wavfile_to_examples(audio_path)
        t = examples if torch.is_tensor(examples) else torch.from_numpy(examples)
        with torch.no_grad():
            emb = model(t.to("cpu")).cpu().numpy()
        return emb.mean(axis=0)
    except Exception as e:
        print(f"    VGGish failed: {e}")
        return np.zeros(128, dtype=np.float32)


# ── OpenSMILE ─────────────────────────────────────────────────────────────────

def get_opensmile_feat(
    audio_path: str,
    csv_path: str,
    opensmile_bin: str = OPENSMILE_BIN,
    opensmile_conf: str = OPENSMILE_CONF,
) -> np.ndarray:
    """
    Extract IS10 paralinguistic features using OpenSMILE.

    Args:
        audio_path: Path to a mono 16kHz .wav file.
        csv_path:       Path to write the intermediate CSV output.
        opensmile_bin:  Path to SMILExtract binary.
        opensmile_conf: Path to OpenSMILE IS10 config.

    Returns:
        numpy array of shape (1582,)
    """
    os.system(
        f'"{opensmile_bin}" '
        f'-C "{opensmile_conf}" '
        f'-I "{audio_path}" -O "{csv_path}" -csvoutput 1 2>/dev/null'
    )

    try:
        with open(csv_path) as f:
            content = f.read()

        lines = content.splitlines()

        # ARFF format (@data section)
        if "@data" in content.lower():
            data_start = next(i + 1 for i, l in enumerate(lines) if l.strip().lower() == "@data")
            data_line = next(l.strip() for l in lines[data_start:] if l.strip())
            parts = data_line.split(",")[1:-1]  # remove filename col and trailing ?

        # Plain CSV format (semicolon or comma separated, with header)
        elif lines[0].startswith("name") or lines[0].startswith("frameTime") or ";" in lines[0]:
            sep = ";" if ";" in lines[0] else ","
            data_line = lines[1].strip()
            parts = data_line.split(sep)[1:]  # skip first (name) col

        # Fallback: numeric values from last line
        else:
            data_line = next(l.strip() for l in reversed(lines) if l.strip())
            parts = data_line.split(",")[1:]

        vals = []
        for p in parts:
            p = p.strip().strip("'\"")
            try:
                vals.append(float(p))
            except ValueError:
                vals.append(0.0)

        feat = np.array(vals, dtype=np.float32)
        print(f"    OpenSMILE parsed shape: {feat.shape}")
        return feat

    except Exception as e:
        print(f"    OpenSMILE failed: {e}")
        return np.zeros(1582, dtype=np.float32)
