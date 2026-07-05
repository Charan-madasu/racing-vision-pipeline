# WEC Vision Pipeline
Multi-vehicle detection, tracking, and race-position analysis from endurance racing video.

Built as a portfolio project targeting computer-vision-for-motorsport roles
(object detection, multi-object tracking, re-identification, homography-based
position mapping, robustness evaluation).

## Problem
Race broadcast video (multi-camera, dynamic, occlusion-heavy) needs to be
turned into structured, actionable data: which car is where, relative to
which other car, at every frame.

## Approach
1. **Data**: sim-racing footage (Assetto Corsa Competizione) paired with
   ground-truth telemetry (position, speed, track distance) used as a
   weakly-supervised labeling source — avoids hand-annotating thousands of
   frames. A small set of real broadcast clips is used for domain-gap
   evaluation only (not training, to respect copyright).
2. **Detection**: YOLOv8 fine-tuned on race car class.
3. **Tracking**: ByteTrack / StrongSORT to maintain car identity through
   occlusions (overtakes, blocking, pit lane).
4. **Re-ID**: appearance embedding + livery/number recognition to
   disambiguate visually similar teammates' cars.
5. **Homography**: project image-space detections onto a top-down track map
   for true relative position / gap calculation.
6. **Evaluation**: mAP for detection; MOTA/MOTP/IDF1 for tracking; explicit
   robustness breakdown by condition (lighting, occlusion, camera angle).
7. **Output**: structured per-frame JSON (car_id, bbox, track_position,
   gap_to_car_ahead) + a Streamlit dashboard replaying a clip with live
   overlays and a top-down map.

## Project Status
See `docs/PROGRESS.md` for current phase and next steps.

## Repo Structure
```
data/           raw footage, processed frames, extracted telemetry
src/detection/  YOLO training + inference
src/tracking/   ByteTrack/StrongSORT integration
src/reid/       appearance embedding + number/livery recognition
src/homography/ camera-to-track-map projection
src/eval/       mAP, MOTA/MOTP/IDF1, robustness breakdown
src/utils/      shared helpers (video IO, config, logging)
configs/        YAML configs for each stage
scripts/        CLI entry points (extract_frames.py, train.py, track.py, evaluate.py)
dashboard/      Streamlit app
notebooks/      exploration / debugging
docs/           design notes, progress log, limitations write-up
```

## Environment
This repo is developed locally (no internet in the dev sandbox), meant to be
run in an environment with GPU + internet access: Google Colab, a local
CUDA machine, or AWS (EC2/SageMaker — matches the AWS stack mentioned in
target job postings).

See `docs/SETUP.md` for how to run each phase.
