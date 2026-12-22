"""Train or resume a YOLOv12 glare experiment."""

import argparse
from pathlib import Path

from scripts.glare_config import model_path, read_config, run_options
from ultralytics.models.yolo.detect.train import GlareTrainer
from ultralytics.utils.glare_distill import distill_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Experiment YAML, required for a new run")
    parser.add_argument("--resume", type=Path, help="Resume a GlareTrainer checkpoint, usually last.pt")
    parser.add_argument("--device", help="Override the configured device")
    parser.add_argument("--batch", type=int, help="Override the configured batch size")
    args = parser.parse_args()
    if not args.config and not args.resume:
        parser.error("--config or --resume is required")
    config = read_config(args.config) if args.config else {}
    data = config.get("data_yaml")
    if args.resume:
        if not args.resume.is_file() or args.resume.suffix != ".pt":
            parser.error("--resume must point to an existing .pt file")
        overrides = {"resume": str(args.resume.resolve())}
        if data:
            overrides["data"] = data
    else:
        if not data:
            parser.error("Set data_yaml in the experiment config")
        distill = config.get("distill")
        weight, _, _ = distill_settings(distill)
        if weight and not (distill.get("teacher_factory") and distill.get("teacher_checkpoint")):
            parser.error("Set distill.teacher_factory and distill.teacher_checkpoint for active distillation")
        overrides = {
            **run_options(config, "train"),
            "model": model_path(config),
            "data": data,
            "glare_distill": distill,
        }
    if args.device is not None:
        overrides["device"] = args.device
    if args.batch is not None:
        overrides["batch"] = args.batch
    GlareTrainer(overrides=overrides).train()


if __name__ == "__main__":
    main()
