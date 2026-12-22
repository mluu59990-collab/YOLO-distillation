"""Read the glare experiment config and translate it to native Ultralytics arguments."""

from pathlib import Path

from ultralytics.nn.tasks import yaml_model_load
from ultralytics.utils import yaml_load


def read_config(path):
    config = yaml_load(Path(path), append_filename=False)
    if not isinstance(config, dict):
        raise ValueError("Glare config must be a YAML mapping")
    return config


def nms_options(config):
    nms = config.get("nms") or {}
    mode = nms.get("mode", "standard")
    if mode not in {"standard", "diou"}:
        raise ValueError("nms.mode must be standard or diou")
    threshold = nms.get("threshold")
    options = {"nms_mode": mode}
    if threshold is not None:
        if not isinstance(threshold, (float, int)) or not 0 <= threshold <= 1:
            raise ValueError("nms.threshold must be between 0 and 1")
        options["iou"] = threshold
    return options


def model_path(config):
    if config.get("model_yaml"):
        path = str(config["model_yaml"])
        model = yaml_model_load(path)
        if model.get("scales") and not model["scale"]:
            raise ValueError("Include the scale in the model_yaml filename or declare scale in the model YAML")
        if config.get("model_scale") and config["model_scale"] != model["scale"]:
            raise ValueError("model_scale must agree with the scale declared by model_yaml")
        return path
    scale = config.get("model_scale")
    if scale not in {"n", "s", "m", "l", "x"}:
        raise ValueError("Set model_scale to n/s/m/l/x or supply model_yaml")
    variant = config.get("variant", "glare")
    if variant not in {"baseline", "dcn", "lska", "glare"}:
        raise ValueError("variant must be baseline, dcn, lska, or glare")
    suffix = "" if variant == "baseline" else f"-{variant}"
    return f"yolov12{scale}{suffix}.yaml"


def run_options(config, section):
    return {
        "imgsz": config.get("imgsz", 640),
        "seed": config.get("seed", 42),
        **(config.get(section) or {}),
        **nms_options(config),
    }
