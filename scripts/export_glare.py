"""Export a detector-only YOLOv12 artifact with Python-side postprocessing."""

import argparse
from pathlib import Path

import torch

from ultralytics.engine.exporter import Exporter
from ultralytics.nn.glare import detector_only
from ultralytics.nn.modules import ModulatedDCNv2
from ultralytics.nn.tasks import attempt_load_one_weight
from ultralytics.utils.checks import check_imgsz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="Trusted detector or GlareTrainer .pt checkpoint")
    parser.add_argument("--output", required=True, type=Path, help="Output filename with the requested format's suffix")
    parser.add_argument("--format", choices=("pt", "torchscript", "onnx", "engine"), default="pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1, help="Trace batch size for an exported backend")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.suffix != f".{args.format}":
        parser.error(f"--output must end in .{args.format}")
    if args.batch < 1:
        parser.error("--batch must be positive")
    if args.output.resolve() == Path(args.weights).resolve():
        parser.error("Choose an output filename distinct from the input checkpoint")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    source, _ = attempt_load_one_weight(args.weights, device="cpu")
    model = detector_only(source)
    if args.format in {"onnx", "engine"} and any(isinstance(m, ModulatedDCNv2) for m in model.modules()):
        parser.error("DCNv2 needs a backend-specific deform_conv2d export implementation; use pt or torchscript")
    size = check_imgsz(args.imgsz, stride=model.stride, min_dim=2)
    sample = torch.rand(1, model.yaml["ch"], *size, generator=torch.Generator().manual_seed(42))
    with torch.inference_mode():
        torch.testing.assert_close(model(sample), source(sample))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "pt":
        torch.save({"model": model}, args.output)
        result = args.output
    else:
        model.pt_path = str(args.output.with_suffix(".pt"))
        result = Exporter(
            overrides=dict(format=args.format, imgsz=size, batch=args.batch, device=args.device, nms=False)
        )(model)
    print(f"Detector exported to {result}")


if __name__ == "__main__":
    main()
