#!/usr/bin/env python3
"""Export OsteoSight segmentation checkpoints to ONNX (run in a training environment).

PyTorch and Ultralytics are deliberately excluded from the production requirements.
Examples:
  python scripts/export_to_onnx.py torch --checkpoint weights/attresunet.pt --arch attresunet --output models/attresunet.onnx --module my_models
  python scripts/export_to_onnx.py yolo --checkpoint weights/p2_yolov8.pt --output models/p2_yolov8.onnx

For custom PyTorch models, pass --module pointing to an importable module exposing
build_model(architecture: str) -> nn.Module. Its forward pass must return logits
with shape (N, 3, 256, 256). The checkpoint can be a state_dict or a dict with
"state_dict". Run this script in Colab or a machine with the training dependencies.
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path


def export_torch(args: argparse.Namespace) -> None:
    import torch
    import onnx

    module = importlib.import_module(args.module)
    model = module.build_model(args.arch)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    model.eval()
    dummy = torch.zeros(1, 3, 256, 256, dtype=torch.float32)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, str(destination), export_params=True, opset_version=17,
        do_constant_folding=True, input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    )
    exported = onnx.load(str(destination))
    onnx.checker.check_model(exported)
    print(f"Verified ONNX export: {destination}")


def export_yolo(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    model = YOLO(args.checkpoint)
    exported = model.export(format="onnx", imgsz=256, opset=17, simplify=True, dynamic=True)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Path(exported).replace(destination)
    print(f"Exported YOLO ONNX: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="backend", required=True)
    torch_parser = subparsers.add_parser("torch", help="Export a 3-class PyTorch segmentation checkpoint")
    torch_parser.add_argument("--checkpoint", required=True)
    torch_parser.add_argument("--arch", required=True, choices=("attresunet", "unet", "segformer"))
    torch_parser.add_argument("--module", required=True, help="Python module exposing build_model(architecture)")
    torch_parser.add_argument("--output", required=True)
    torch_parser.set_defaults(run=export_torch)
    yolo_parser = subparsers.add_parser("yolo", help="Export Ultralytics YOLOv8-Seg/P2 weights")
    yolo_parser.add_argument("--checkpoint", required=True, help="Ultralytics .pt weights")
    yolo_parser.add_argument("--output", required=True)
    yolo_parser.set_defaults(run=export_yolo)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
