# Progress Log

## Phase 0 — Project Setup (DONE, 2026-07-04)
- Repo structure scaffolded
- README, requirements.txt written
- Config templates created

## Phase 1 — Data Collection & Manual Labeling (NEXT) — Path B (no sim)
Goal: get labeled race-car bounding boxes from real broadcast footage.
See `docs/DATA_COLLECTION.md` for full detail.

Steps:
- [ ] Source 8-12 short WEC/endurance/F1 broadcast or onboard clips
      covering varied conditions (day/night/rain, wide shots, close
      battles, similar-livery teammates)
- [ ] Extract frames at ~2-5 fps with `scripts/extract_frames.py`
- [ ] Upload frames to Roboflow (free tier) and hand-label bounding boxes
      (target: 500-800 labeled boxes across ~300-400 frames)
- [ ] Export dataset in YOLO format, split train/val/test (70/20/10)
- [ ] Hold out 1-2 full clips entirely (not just frames) as a true
      unseen-sequence test set for tracking evaluation later

Output: `data/processed/` with images + YOLO-format label files
(via Roboflow export), documented in `docs/DATA_COLLECTION.md`.

## Phase 2 — Detection (baseline)
- [ ] Fine-tune YOLOv8n/s on auto-labeled sim data
- [ ] Evaluate mAP@50/mAP@50-95 on held-out sim data AND on real clips
      (this gap = your "domain robustness" finding)

## Phase 3 — Tracking
- [ ] Integrate ByteTrack on top of detections
- [ ] Evaluate MOTA/MOTP/IDF1 on a tracked sequence with manual ID
      ground-truth (small hand-checked segment)

## Phase 4 — Re-ID for similar vehicles
- [ ] Add appearance embedding for re-identification after occlusion
- [ ] Add livery number OCR as a secondary ID signal

## Phase 5 — Homography / track map
- [ ] Calibrate image-to-track-map homography per camera
- [ ] Compute relative gaps between cars on the track map

## Phase 6 — Evaluation & robustness report
- [ ] Break down performance by condition: occlusion, lighting, camera angle,
      similar-livery pairs
- [ ] Write up limitations + recommendations (mirrors the JD's documentation
      requirement)

## Phase 7 — Dashboard
- [ ] Streamlit replay viewer: video + bounding boxes + IDs + top-down map

---
**Current focus: Phase 1.**
Compute: Google Colab (free GPU).
Next concrete action: source clips + start labeling in Roboflow
(see `docs/DATA_COLLECTION.md`).
