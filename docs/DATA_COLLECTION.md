# Data Collection & Labeling (Path B — real clips, manual labeling)

## 1. Sourcing clips
Use short, publicly available motorsport clips. Good sources:
- Official WEC/FIA YouTube highlight uploads
- F1TV/F1 official YouTube channel highlight clips
- Onboard camera compilations from official series channels

**Guidelines to keep this legitimate:**
- Use short clips (10-30 sec each) — this is for a non-commercial,
  educational/portfolio ML project, not redistribution of the footage
- Do NOT re-upload or publish the raw video clips themselves anywhere
  public (GitHub, LinkedIn) — only publish your code, model, metrics, and
  a few annotated *example frames* with clear attribution
- Prefer variety over volume: aim for clips that cover different
  conditions rather than one long clip

**Target clip list (aim for ~10 clips, 15-25 sec each):**
| # | Condition | Why it matters |
|---|---|---|
| 1-2 | Wide trackside shot, daylight, clear | Baseline/easy case |
| 3-4 | Close battle / overtake | Occlusion case |
| 5 | Night race (Le Mans night section) | Lighting robustness |
| 6 | Rain/wet conditions | Lighting/visibility robustness |
| 7-8 | Same-team cars near each other | Visually-similar-vehicle case |
| 9 | Onboard camera (different perspective) | Camera-angle robustness |
| 10 | Pit lane / pit stop | Different scene layout |

Save these under `data/raw/` as `clip01.mp4`, `clip02.mp4`, etc. Keep a
`data/raw/clip_manifest.csv` noting source URL, condition tag, and
license/attribution note for each.

## 2. Frame extraction
```bash
python scripts/extract_frames.py --video data/raw/clip01.mp4 \
    --out data/processed/clip01 --fps 3
```
~3 fps avoids near-duplicate frames while still giving enough temporal
variety. For a 20 sec clip that's ~60 frames; across 10 clips ≈ 500-600
frames — labeling a subset of ~300-400 of these is plenty for a YOLO
fine-tune demo.

## 3. Labeling with Roboflow (free tier)
1. Create a free account at roboflow.com, new project → Object Detection
2. Upload extracted frames
3. Classes (start simple, expand later if time allows):
   - `car` (single class MVP — fastest to a working pipeline)
   - Optional v2 classes once MVP works: `car_hypercar`, `car_gt3`, or
     per-team classes if you want livery-level distinction
4. Draw tight bounding boxes around each visible car (partially occluded
   cars: box the visible extent, don't guess the hidden part)
5. Annotation tips for consistency:
   - Always box the full visible vehicle body including mirrors
   - Skip frames where a car is <10% visible (not useful for training)
   - Be consistent about excluding vehicle shadows from the box
6. Generate a version → apply Roboflow's built-in augmentation
   (brightness/contrast variation covers some of the lighting-robustness
   goal automatically) → export in **YOLOv8 PyTorch format**
7. Download and unzip into `data/processed/dataset/` — should give you
   `train/`, `valid/`, `test/` folders each with `images/` and `labels/`,
   plus a `data.yaml`

## 4. Held-out test clips (for tracking, later)
Pick 1-2 full clips (e.g. clip09, clip10) and do NOT include their frames
in the Roboflow labeling round at all. These stay as full, untouched video
files — used later in Phase 3 to evaluate tracking on a continuous unseen
sequence, which is a stronger demo than shuffled single frames.

## Definition of done for Phase 1
- [ ] `data/raw/` has ~10 clips + manifest
- [ ] `data/processed/dataset/` has Roboflow YOLO export with
      train/valid/test splits
- [ ] `data.yaml` from Roboflow copied into `configs/data.yaml`
- [ ] 1-2 clips reserved untouched for tracking evaluation
