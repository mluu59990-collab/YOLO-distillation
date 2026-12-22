# Ultralytics AGPL-3.0 License - https://ultralytics.com/license

from copy import deepcopy

import torch
from torch import nn

from ultralytics.nn.modules import A2C2f, C3k2, LSKA
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER
from ultralytics.utils.glare_distill import distill_settings, feature_mse


class GlareDetectionModel(DetectionModel):
    """YOLOv12 with optional training-only feature adapters."""

    def __init__(self, cfg, ch=3, nc=None, verbose=True, distill=None):
        super().__init__(cfg, ch, nc, verbose)
        self.lambda_feature, self.feature_alpha, teacher_channels = distill_settings(distill)
        self.feature_adapters = nn.ModuleDict()
        self.feature_layers = {}
        if self.lambda_feature:
            taps = {"p3": 4, "p4": 6, "p5": len(self.yaml["backbone"]) - 1}
            for name, channels in teacher_channels.items():
                index = taps[name]
                layer = self.model[index]
                if isinstance(layer, LSKA):
                    student_channels = layer.projection.out_channels
                elif isinstance(layer, (C3k2, A2C2f)):
                    student_channels = layer.cv2.conv.out_channels
                else:
                    raise ValueError(f"Unsupported YOLOv12 feature layer {index} for {name}")
                self.feature_layers[name] = index
                self.feature_adapters[name] = nn.Conv2d(student_channels, channels, 1)

    def loss(self, batch, preds=None):
        if not self.training or not self.lambda_feature:
            return super().loss(batch, preds)
        if preds is not None:
            raise ValueError("Distillation requires predictions and student features from the same forward")
        if "teacher_features" not in batch:
            raise ValueError("GlareTrainer must supply teacher_features for distillation")
        capture = dict.fromkeys(self.feature_layers.values())
        preds = self._predict_once(batch["img"], capture=capture)
        detection, items = super().loss(batch, preds)
        student = {name: capture[index] for name, index in self.feature_layers.items()}
        raw = feature_mse(student, batch["teacher_features"], self.feature_adapters, self.feature_alpha)
        weighted = self.lambda_feature * raw
        batch_size = batch["img"].shape[0]
        total = detection + weighted * batch_size
        self.feature_metrics = torch.stack((raw.detach(), weighted.detach(), total.detach() / batch_size))
        return total, items

    def load(self, weights, verbose=True):
        load_glare_weights(self, weights["model"] if isinstance(weights, dict) else weights, verbose)


def _detector_layers(model):
    """Describe layers in baseline coordinates, resolving references through inserted LSKA."""
    indices, description, attention = {}, {}, {}
    for index, (source, repeats, module, args) in enumerate(model.yaml["backbone"] + model.yaml["head"]):
        if module == "LSKA":
            if source != -1:
                raise ValueError("Weight remapping expects LSKA directly after its input")
            indices[index] = indices[index - 1]
            attention[indices[index]] = index
            continue
        inputs = source if isinstance(source, list) else [source]
        inputs = tuple(indices.get(link if link >= 0 else index + link, -1) for link in inputs)
        name = "C3k2" if module == "C3k2DCNv2" else module
        description[index] = (inputs, repeats, name, args)
        indices[index] = len(description) - 1
    return description, attention


def load_glare_weights(target, source, verbose=True):
    """Transfer compatible tensors between same-scale YOLOv12 variants in baseline coordinates."""
    old, old_attention = _detector_layers(source)
    new, new_attention = _detector_layers(target)
    source_scale = source.yaml.get("scale") or next(iter(source.yaml["scales"]))
    target_scale = target.yaml.get("scale") or next(iter(target.yaml["scales"]))
    if (
        source_scale != target_scale
        or source.yaml["scales"][source_scale] != target.yaml["scales"][target_scale]
        or list(old.values()) != list(new.values())
    ):
        raise ValueError("Pretrained transfer requires the same YOLOv12 scale and compatible layer topology")
    layer_map = dict(zip(old, new))
    layer_map.update({index: new_attention[tap] for tap, index in old_attention.items() if tap in new_attention})
    matched = {}
    source_unused = []
    target_state = target.state_dict()
    for key, value in source.state_dict().items():
        parts = key.split(".", 2)
        if parts[0] == "model" and int(parts[1]) in layer_map:
            mapped = f"model.{layer_map[int(parts[1])]}.{parts[2]}"
            if mapped in target_state and target_state[mapped].shape == value.shape:
                matched[mapped] = value
                continue
        source_unused.append(key)
    missing, unexpected = target.load_state_dict(matched, strict=False)
    if verbose:
        LOGGER.info(
            f"Transferred {len(matched)}/{len(target_state)} tensors; missing={len(missing)}, "
            f"unexpected/unused={len(unexpected) + len(source_unused)}"
        )
        LOGGER.debug(f"Missing: {missing}; unexpected: {unexpected}; unused source: {source_unused}")


def detector_only(source):
    """Build a plain detection model with an exact copy of the detector parameters."""
    model = DetectionModel(deepcopy(source.yaml), verbose=False)
    model.load_state_dict(
        {key: value for key, value in source.state_dict().items() if not key.startswith("feature_adapters.")},
        strict=True,
    )
    model.names = deepcopy(source.names)
    model.task = "detect"
    return model.eval()
