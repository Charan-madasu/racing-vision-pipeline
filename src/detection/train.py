"""
Fine-tune YOLOv8 on the labeled race-car dataset.

Run on Colab (GPU runtime) or any machine with a CUDA GPU:
    python -m src.detection.train --config configs/detection.yaml

On Colab, first:
    !pip install ultralytics
    from google.colab import drive; drive.mount('/content/drive')
    # then point --config / data.yaml paths at your Drive-mounted dataset
"""
import argparse

import yaml
from ultralytics import YOLO


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def train(cfg: dict):
    model = YOLO(cfg["model"])

    results = model.train(
        data=cfg["data"],
        epochs=cfg.get("epochs", 80),
        imgsz=cfg.get("imgsz", 640),
        batch=cfg.get("batch", 16),
        patience=cfg.get("patience", 15),
        project=cfg.get("project", "runs/detect"),
        name=cfg.get("name", "wec_cars"),
        hsv_h=cfg.get("hsv_h", 0.015),
        hsv_s=cfg.get("hsv_s", 0.7),
        hsv_v=cfg.get("hsv_v", 0.4),
        degrees=cfg.get("degrees", 0.0),
        translate=cfg.get("translate", 0.1),
        scale=cfg.get("scale", 0.5),
        fliplr=cfg.get("fliplr", 0.5),
        mosaic=cfg.get("mosaic", 1.0),
        val=cfg.get("val", True),
        save_json=cfg.get("save_json", True),
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/detection.yaml", help="Path to training config"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
