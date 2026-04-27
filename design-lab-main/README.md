# Multimodal Emotion Feature Extraction

Extract visual, motion, and audio features from videos for emotion recognition tasks.

## Features Extracted

| File | Model | Shape | Description |
|------|-------|-------|-------------|
| `resnet50_sample.h5` | ResNet50 | (2048,) | Appearance features, mean-pooled over frames |
| `i3d_sample.h5` | I3D | (1024,) | Spatiotemporal features |
| `flownet_sample.h5` | FlowNetS | (1024,) | Motion features from frame pairs |
| `vggish_sample.h5` | VGGish | (128,) | Deep audio embeddings |
| `emobase_sample.h5` | OpenSMILE IS10 | (1582,) | Paralinguistic audio features |

## File Structure

```
├── main.py                  # Main pipeline (run this)
├── step1_extract_frames.py  # Frame sampling from video
├── step2_extract_audio.py   # Audio extraction via ffmpeg
├── step3_visual_features.py # ResNet50 + I3D
├── step4_flownet_features.py# FlowNetS optical flow
├── step5_audio_features.py  # VGGish + OpenSMILE
├── step6_attendaffectnet_inference.py # Pretrained model inference + plots
├── requirements.txt
└── .gitignore
```

## Setup (Google Colab)

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Clone external model repos
git clone https://github.com/piergiaj/pytorch-i3d
wget https://github.com/piergiaj/pytorch-i3d/raw/master/models/rgb_imagenet.pt
git clone https://github.com/ClementPinard/FlowNetPytorch.git

# 3. OpenSMILE is built automatically on first run
```

## Usage

```python
python main.py \
  --input-root /content/drive/MyDrive/emotion_videos \
  --output-root /content/drive/MyDrive/features
```

Output features are saved under `features/<subfolder>/<video_name>/`.

## Next Phase: Pretrained AttendAffectNet Inference

After `main.py` creates the five `.h5` feature files, run the pretrained
AttendAffectNet models on those features:

```bash
git clone https://github.com/ivyha010/AttendAffectNet.git /content/AttendAffectNet

python step6_attendaffectnet_inference.py \
  --attendaffectnet-path /content/AttendAffectNet \
  --features-root /content/drive/MyDrive/features \
  --predictions-root /content/drive/MyDrive/predictions \
  --plots-root /content/drive/MyDrive/plots \
  --plot
```

The script expects pretrained `.pth` files in
`/content/AttendAffectNet/trained_models`. Use `--model-dir` if your model files
are stored somewhere else.

## Output Structure

```
features/
└── anger/
    └── video_001/
        ├── resnet50_sample.h5
        ├── i3d_sample.h5
        ├── flownet_sample.h5
        ├── vggish_sample.h5
        └── emobase_sample.h5
```
