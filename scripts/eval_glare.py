"""Validate a YOLOv12 checkpoint with standard or DIoU NMS."""

import argparse

from scripts.glare_config import read_config, run_options
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment YAML with data and NMS settings")
    parser.add_argument("--weights", required=True, help="Detector or GlareTrainer checkpoint")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    config = read_config(args.config)
    if not config.get("data_yaml"):
        parser.error("Set data_yaml in the experiment config")
    options = run_options(config, "eval")
    options.update(data=config["data_yaml"], split=args.split)
    YOLO(args.weights, task="detect").val(**options)


if __name__ == "__main__":
    main()
