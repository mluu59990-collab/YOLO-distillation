"""Synthetic CPU coverage for YOLOv12 glare variants and training-only distillation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import nn

from ultralytics.models.yolo.detect.train import GlareTrainer
from ultralytics.nn.glare import GlareDetectionModel, detector_only
from ultralytics.nn.modules import C3k2, C3k2DCNv2, LSKA, ModulatedDCNv2
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.glare_distill import EnhancementTeacher, build_teacher, feature_mse


class StubTeacher(EnhancementTeacher):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 4, 1)
        self.calls = 0

    def forward_features(self, images):
        self.calls += 1
        assert not self.training and not torch.is_grad_enabled()
        return {"p3": self.projection(images)}


def stub_factory(path):
    teacher = StubTeacher()
    teacher.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return teacher


class GlareModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_variants_and_remapped_neck(self):
        torch.manual_seed(42)
        baseline = DetectionModel("yolov12n.yaml", verbose=False)
        for variant in ("dcn", "lska", "glare"):
            with self.subTest(variant=variant):
                model = GlareDetectionModel(f"yolov12n-{variant}.yaml", verbose=False)
                model.load(baseline, verbose=False)
                p5 = len(model.yaml["backbone"]) - 1
                self.assertEqual(model.stride.tolist(), [8, 16, 32])
                self.assertEqual(model.model[-1].f, [14, 17, 20] if p5 == 8 else [15, 18, 21])
                self.assertEqual(model.model[2].__class__, C3k2 if variant == "lska" else C3k2DCNv2)
                if p5 == 9:
                    self.assertIsInstance(model.model[9], LSKA)
                for index in range(9, len(baseline.model)):
                    expected = baseline.model[index].state_dict()
                    measured = model.model[index + p5 - 8].state_dict()
                    self.assertEqual(expected.keys(), measured.keys())
                    for name in expected:
                        torch.testing.assert_close(measured[name], expected[name])
                capture = dict.fromkeys([4, 6, p5])
                preds = model._predict_once(torch.rand(2, 3, 64, 64), capture=capture)
                self.assertEqual([x.shape[-2:] for x in capture.values()], [(8, 8), (4, 4), (2, 2)])
                sum(x.square().mean() for x in preds).backward()
                for layer in model.modules():
                    if isinstance(layer, ModulatedDCNv2):
                        gradients = layer.offset_mask.weight.grad
                        self.assertTrue(torch.isfinite(gradients).all())
                        self.assertTrue(gradients[:18].any() and gradients[18:].any())

    def test_c3k_branch(self):
        block = C3k2DCNv2(16, 32, 2, c3k=True)
        self.assertEqual(sum(isinstance(m, ModulatedDCNv2) for m in block.modules()), 4)
        self.assertEqual(block(torch.rand(2, 16, 12, 12)).shape, (2, 32, 12, 12))

    def test_feature_mse(self):
        features = torch.rand(2, 3, 5, 5, requires_grad=True)
        target = features.detach().clone().requires_grad_()
        adapters = {"p3": nn.Identity()}
        weights = {"p3": 1.0}
        raw = feature_mse({"p3": features}, {"p3": target}, adapters, weights)
        self.assertEqual(raw.item(), 0)
        raw = feature_mse({"p3": features}, {"p3": target + 1}, adapters, weights)
        raw.backward()
        self.assertEqual(raw.item(), 1)
        self.assertIsNone(target.grad)
        self.assertTrue(features.grad.any())
        with self.assertRaises(ValueError):
            feature_mse({"p3": features}, {"p3": target[:1]}, adapters, weights)

    def test_loss_reduction_and_detector_only(self):
        for batch_size in (1, 2):
            with self.subTest(batch_size=batch_size):
                torch.manual_seed(42)
                model = GlareDetectionModel(
                    "yolov12n-glare.yaml",
                    verbose=False,
                    distill={"enabled": True, "lambda_feature": 0.1, "teacher_channels": {"p3": 4}},
                )
                model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
                batch = {
                    "img": torch.rand(batch_size, 3, 64, 64),
                    "batch_idx": torch.arange(batch_size),
                    "cls": torch.zeros(batch_size, 1),
                    "bboxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]] * batch_size),
                    "teacher_features": {"p3": torch.rand(batch_size, 4, 4, 4, requires_grad=True)},
                }
                with self.assertRaisesRegex(ValueError, "same forward"):
                    model.loss(batch, preds=[])
                calls = []
                hook = model.model[0].register_forward_hook(lambda *_: calls.append(1))
                total, items = model(batch)
                hook.remove()
                self.assertEqual(calls, [1])
                total.backward()
                self.assertTrue(torch.isfinite(model.feature_adapters["p3"].weight.grad).all())
                self.assertTrue(model.feature_adapters["p3"].weight.grad.any())
                self.assertIsNone(batch["teacher_features"]["p3"].grad)
                combined_grad = model.model[0].conv.weight.grad.clone()
                model.zero_grad()
                model.lambda_feature = 0
                batch.pop("teacher_features")
                det, det_items = model(batch)
                det.backward()
                self.assertFalse(torch.allclose(combined_grad, model.model[0].conv.weight.grad))
                torch.testing.assert_close(items, det_items)
                torch.testing.assert_close(total.detach() - det.detach(), model.feature_metrics[1] * batch_size)

                model.eval()
                model.lambda_feature = 0.1
                model.loss(batch)
                stripped = detector_only(model)
                with torch.no_grad():
                    torch.testing.assert_close(stripped(batch["img"])[0], model(batch["img"])[0])
                self.assertFalse(hasattr(stripped, "feature_adapters"))

    def test_teacher_checkpoint_and_preprocess(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "stub.pt"
            torch.save(StubTeacher().state_dict(), path)
            settings = {"teacher_factory": f"{__name__}:stub_factory", "teacher_checkpoint": str(path)}
            trainer = object.__new__(GlareTrainer)
            trainer.device = torch.device("cpu")
            trainer.args = SimpleNamespace(multi_scale=False)
            trainer.feature_alpha = {"p3": 1}
            trainer.model = nn.Identity()
            trainer.teacher = build_teacher(settings, trainer.device)
            self.assertFalse(trainer.teacher.training)
            self.assertTrue(all(not p.requires_grad for p in trainer.teacher.parameters()))

            def batch():
                return {"img": torch.full((1, 3, 8, 8), 255, dtype=torch.uint8)}

            first = trainer.preprocess_batch(batch())
            self.assertEqual(trainer.teacher.calls, 1)
            self.assertFalse(first["teacher_features"]["p3"].requires_grad)
            torch.testing.assert_close(first["img"], torch.ones_like(first["img"]))
            trainer.model.eval()
            self.assertNotIn("teacher_features", trainer.preprocess_batch(batch()))
            trainer.model.train()
            teacher = trainer.teacher
            trainer.teacher = None
            self.assertNotIn("teacher_features", trainer.preprocess_batch(batch()))
            self.assertEqual(teacher.calls, 1)
            self.assertEqual(len(settings["teacher_sha256"]), 64)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                build_teacher(settings, trainer.device)

    def test_multilevel_distillation(self):
        alpha = {"p3": 0.5, "p4": 0.25, "p5": 0.25}
        channels = {"p3": 4, "p4": 8, "p5": 12}
        model = GlareDetectionModel(
            "yolov12n-glare.yaml",
            verbose=False,
            distill={"enabled": True, "features": list(alpha), "alpha": alpha, "teacher_channels": channels},
        )
        model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        total, _ = model({
            "img": torch.rand(1, 3, 64, 64),
            "batch_idx": torch.tensor([0]),
            "cls": torch.zeros(1, 1),
            "bboxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]]),
            "teacher_features": {name: torch.rand(1, channel_count, 3, 3) for name, channel_count in channels.items()},
        })
        total.backward()
        self.assertEqual(model.feature_layers, {"p3": 4, "p4": 6, "p5": 9})
        self.assertTrue(all(adapter.weight.grad.any() for adapter in model.feature_adapters.values()))
