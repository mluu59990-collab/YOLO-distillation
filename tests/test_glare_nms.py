"""Regression coverage for standard and DIoU detection postprocessing."""

import unittest

import torch

from ultralytics.utils.glare_nms import diou_nms
from ultralytics.utils.ops import non_max_suppression


class GlareNmsTests(unittest.TestCase):
    def test_metric_class_awareness_and_limits(self):
        boxes = torch.tensor(
            [[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10], [2, 0, 12, 10], [0, 0, 0, 0]],
            dtype=torch.float32,
        )
        scores = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5])
        classes = torch.tensor([0, 0, 1, 0, 0])
        # The shifted box has IoU 0.667 and DIoU about 0.650.
        keep = diou_nms(boxes, scores, classes, 0.66)
        self.assertEqual(keep.tolist(), [0, 2, 3, 4])
        self.assertEqual(diou_nms(boxes, scores, classes, 0.66, agnostic=True).tolist(), [0, 3, 4])
        self.assertEqual(diou_nms(boxes, scores, classes, 0.66, max_det=2).tolist(), [0, 2])
        self.assertEqual(diou_nms(boxes[:0], scores[:0], classes[:0], 0.66).tolist(), [])
        self.assertEqual(diou_nms(boxes[-1:], scores[-1:], classes[-1:], 0.66).tolist(), [0])
        if torch.cuda.is_available():
            self.assertTrue(torch.equal(keep, diou_nms(boxes.cuda(), scores.cuda(), classes.cuda(), 0.66).cpu()))

    def test_dispatch_standard_regression(self):
        # BCN layout, xywh, two classes. Seven boxes keep the normal dense-detection branch.
        prediction = torch.tensor(
            [[[5, 7, 5, 40, 50, 60, 70], [5] * 7, [10] * 7, [10] * 7,
              [0.9, 0.8, 0.0, 0.01, 0.01, 0.01, 0.01], [0.0, 0.0, 0.7, 0.01, 0.01, 0.01, 0.01]]]
        )
        default = non_max_suppression(prediction.clone(), iou_thres=0.66)[0]
        explicit = non_max_suppression(prediction.clone(), iou_thres=0.66, nms_mode="standard")[0]
        diou = non_max_suppression(prediction.clone(), iou_thres=0.66, nms_mode="diou")[0]
        torch.testing.assert_close(default, explicit)
        torch.testing.assert_close(default[:, 4], torch.tensor([0.9, 0.7]))
        torch.testing.assert_close(diou[:, 4], torch.tensor([0.9, 0.8, 0.7]))
        selected = non_max_suppression(prediction.clone(), iou_thres=0.66, classes=[1], nms_mode="diou")[0]
        torch.testing.assert_close(selected[:, 4], torch.tensor([0.7]))
        with self.assertRaises(ValueError):
            non_max_suppression(prediction.clone(), nms_mode="invalid")

    def test_preserve_special_branches(self):
        end_to_end = torch.tensor([[[1.0, 2, 3, 4, 0.8, 0], [1.0, 2, 3, 4, 0.7, 0]]])
        rotated = torch.tensor([[[5] * 7, [5] * 7, [10] * 7, [10] * 7,
                                 [0.9, 0.8, 0.01, 0.01, 0.01, 0.01, 0.01], [0.1] * 7]])
        for prediction, kwargs in ((end_to_end, {}), (rotated, {"rotated": True, "nc": 1})):
            expected = non_max_suppression(prediction.clone(), **kwargs)
            actual = non_max_suppression(prediction.clone(), nms_mode="diou", **kwargs)
            torch.testing.assert_close(actual, expected)
