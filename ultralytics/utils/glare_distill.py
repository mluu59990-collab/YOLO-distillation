# Ultralytics AGPL-3.0 License - https://ultralytics.com/license

import hashlib
import importlib
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class EnhancementTeacher(nn.Module):
    """Adapter for a pretrained enhancement model receiving RGB images in [0, 1]."""

    def forward_features(self, images):
        """Return named NCHW tensors after applying the teacher's own normalization and color order."""
        raise NotImplementedError


def distill_settings(settings):
    """Validate active distillation settings and return the loss configuration."""
    settings = {} if settings is None else settings
    if not isinstance(settings, dict):
        raise ValueError("glare_distill must be a mapping")
    enabled = settings.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("distill.enabled must be a boolean")
    if not enabled:
        return 0.0, {}, {}
    weight = float(settings.get("lambda_feature", 0.1))
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("lambda_feature must be finite and nonnegative")
    if weight == 0:
        return 0.0, {}, {}

    features = settings.get("features", ["p3"])
    alpha = settings.get("alpha", {"p3": 1.0})
    channels = settings.get("teacher_channels", {})
    if (
        not isinstance(features, (list, tuple))
        or not features
        or any(name not in ("p3", "p4", "p5") for name in features)
        or len(features) != len(set(features))
        or not isinstance(alpha, dict)
        or not isinstance(channels, dict)
        or set(features) != set(alpha)
        or set(features) != set(channels)
    ):
        raise ValueError("features, alpha and teacher_channels must name the same distinct taps from p3/p4/p5")
    alpha = {name: float(alpha[name]) for name in features}
    if any(not math.isfinite(value) or value <= 0 for value in alpha.values()) or not math.isclose(
        sum(alpha.values()), 1.0, abs_tol=1e-6
    ):
        raise ValueError("Feature weights must be positive and sum to 1")
    if any(type(value) is not int or value <= 0 for value in channels.values()):
        raise ValueError("teacher_channels must contain positive integers")
    return weight, alpha, channels


def build_teacher(settings, device):
    """Load the user-specified teacher once per training process and record the checkpoint hash."""
    factory = settings.get("teacher_factory")
    checkpoint = settings.get("teacher_checkpoint")
    if not isinstance(factory, str) or ":" not in factory or not checkpoint:
        raise ValueError("Distillation requires teacher_factory (module:function) and teacher_checkpoint")
    path = Path(checkpoint).expanduser().resolve(strict=True)
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    digest = checksum.hexdigest()
    if settings.get("teacher_sha256") not in (None, digest):
        raise ValueError(f"Teacher checkpoint SHA-256 mismatch for {path}")
    module, function = factory.split(":", 1)
    teacher = getattr(importlib.import_module(module), function)(path)
    if not isinstance(teacher, EnhancementTeacher):
        raise TypeError("teacher_factory must return an EnhancementTeacher")
    settings.update(teacher_checkpoint=str(path), teacher_sha256=digest)
    return teacher.to(device=device, dtype=torch.float32).requires_grad_(False).eval()


def feature_mse(student, teacher, adapters, alpha):
    """Compute weighted FP32 MSE after 1x1 projection and spatial alignment."""
    terms = []
    for name, weight in alpha.items():
        if name not in student or name not in teacher:
            raise ValueError(f"Missing student or teacher feature {name!r}")
        target = teacher[name].detach().float()
        aligned = adapters[name](student[name]).float()
        if target.ndim != 4 or aligned.shape[:2] != target.shape[:2]:
            raise ValueError(f"Feature {name}: student {tuple(aligned.shape)}, teacher {tuple(target.shape)}")
        if aligned.shape[-2:] != target.shape[-2:]:
            aligned = F.interpolate(aligned, size=target.shape[-2:], mode="bilinear", align_corners=False)
        terms.append(weight * F.mse_loss(aligned, target))
    loss = torch.stack(terms).sum()
    # Any nonfinite selected feature produces a nonfinite MSE.
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite glare feature MSE")
    return loss
