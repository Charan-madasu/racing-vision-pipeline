"""
Extract frames from a video at a target FPS for labeling.

Usage:
    python scripts/extract_frames.py --video data/raw/clip01.mp4 \
        --out data/processed/clip01 --fps 3
"""
import argparse
import os

import cv2


def extract_frames(video_path: str, out_dir: str, target_fps: float) -> int:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(1, round(source_fps / target_fps))

    clip_name = os.path.splitext(os.path.basename(video_path))[0]

    frame_idx = 0
    saved_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            out_path = os.path.join(
                out_dir, f"{clip_name}_f{saved_idx:05d}.jpg"
            )
            cv2.imwrite(out_path, frame)
            saved_idx += 1

        frame_idx += 1

    cap.release()
    return saved_idx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument(
        "--out", required=True, help="Output directory for extracted frames"
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=3.0,
        help="Target extraction frame rate (default: 3.0)",
    )
    args = parser.parse_args()

    n_saved = extract_frames(args.video, args.out, args.fps)
    print(f"Saved {n_saved} frames from {args.video} -> {args.out}")


if __name__ == "__main__":
    main()
