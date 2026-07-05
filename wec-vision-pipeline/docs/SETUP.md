# Setup

## Compute environment options
| Option | Pros | Cons |
|---|---|---|
| Google Colab (free/Pro) | Free GPU (T4/A100), zero setup | Session limits, need to re-mount data each session |
| Local GPU machine | Full control, persistent, can run ACC itself | Needs decent GPU (6GB+ VRAM works for YOLOv8n/s) |
| AWS EC2 (g4dn/g5) | Matches JD's AWS stack — good CV talking point | Costs money past free tier |

Recommendation: **prototype on Colab**, move final training + the "AWS S3
data access" step to a small EC2 instance once the pipeline works — gives
you the AWS story for the CV without paying for GPU time throughout
development.

## Getting sim racing data + telemetry (Phase 1)
Assetto Corsa Competizione is the closest visual match to real GT3/LMP
endurance racing (same tracks/liveries as WEC-adjacent series) and exposes
live telemetry.

Two paths depending on what you have access to:

**A. You own ACC (Steam, ~20-25 EUR, frequently on sale)**
- Run a replay/race session, record footage with OBS (free) from a
  trackside/fixed camera for easiest calibration
- Read telemetry live via ACC's shared memory API (community Python
  wrappers exist, e.g. `pyaccsharedmemory`) and log it to CSV in sync with
  the recording (frame timestamp -> car world position, speed, track %)

**B. No ACC / no gaming PC**
- Fallback: use publicly available onboard/trackside F1 or endurance
  racing highlight clips for a **detection-only** version (skip
  auto-labeling from telemetry, hand-label a small set instead using
  CVAT or Roboflow's free tier — a few hundred boxes is enough for a
  YOLOv8 fine-tune demo)
- This is a smaller, faster version of Phase 1 — still hits every JD
  bullet point except the "novel weak-supervision" angle

Tell me which path you're on and I'll tailor `scripts/extract_frames.py`
and `scripts/generate_labels_from_telemetry.py` (or swap in a
Roboflow/CVAT import script for path B).

## Install
```bash
python -m venv venv
source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Run order (once data exists)
```bash
python scripts/extract_frames.py --video data/raw/session1.mp4 --out data/processed/session1
python scripts/generate_labels_from_telemetry.py --frames data/processed/session1 --telemetry data/telemetry/session1.csv
python -m src.detection.train --config configs/detection.yaml
python -m src.tracking.track --config configs/tracking.yaml --video data/raw/session1.mp4
python -m src.eval.evaluate --config configs/eval.yaml
streamlit run dashboard/app.py
```
