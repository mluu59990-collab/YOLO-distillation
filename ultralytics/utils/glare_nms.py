# Ultralytics AGPL-3.0 License - https://ultralytics.com/license

import torch


def diou_nms(boxes_xyxy, scores, classes, threshold, agnostic=False, max_det=300):
    """Greedily suppress same-class boxes above the DIoU threshold, in score order."""
    order = scores.argsort(descending=True, stable=True)
    if not order.numel() or max_det <= 0:
        return order[:0]

    # FP32 avoids overflow when squaring pixel distances from FP16 predictions.
    boxes = boxes_xyxy.float()
    top_left, bottom_right = boxes[:, :2], boxes[:, 2:]
    centers = (top_left + bottom_right) / 2
    areas = (bottom_right - top_left).clamp_min(0).prod(dim=1)
    keep = []
    while order.numel() and len(keep) < max_det:
        first, remaining = order[:1], order[1:]
        keep.append(first)
        if not remaining.numel() or len(keep) == max_det:
            break
        intersection = (
            torch.minimum(bottom_right[first], bottom_right[remaining])
            - torch.maximum(top_left[first], top_left[remaining])
        ).clamp_min(0).prod(dim=1)
        union = areas[first] + areas[remaining] - intersection
        diagonal_squared = (
            torch.maximum(bottom_right[first], bottom_right[remaining])
            - torch.minimum(top_left[first], top_left[remaining])
        ).square().sum(dim=1)
        distance_squared = (centers[first] - centers[remaining]).square().sum(dim=1)
        diou = intersection / union.clamp_min(1e-7) - distance_squared / diagonal_squared.clamp_min(1e-7)
        suppress = diou > threshold
        if not agnostic:
            suppress &= classes[first] == classes[remaining]
        order = remaining[~suppress]
    return torch.cat(keep)
