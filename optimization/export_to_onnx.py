import argparse
import subprocess
from pathlib import Path

import onnx
from ultralytics import YOLO


def export_to_onnx(
    model_path: str = "models/latest.pt",
    onnx_path: str = "models/model.onnx",
    imgsz: int = 640,
    opset: int = 12,
    dynamic: bool = True,
    simplify: bool = True,
):
    """
    Export PyTorch YOLO model → ONNX → (optional) Simplified ONNX
    This version is TensorRT-friendly and matches the assessment requirements.
    """

    model_path = Path(model_path)
    onnx_path = Path(onnx_path)

    print(f"[INFO] Loading YOLO model from: {model_path}")
    model = YOLO(str(model_path))

    print("[INFO] Exporting to ONNX...")
    model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        dynamic=dynamic,     # dynamic batch + shape
        simplify=False,      # simplify manually later
        device="cpu",
    )

    # YOLO exports to models/latest.onnx → rename
    default_onnx = model_path.with_suffix(".onnx")
    if default_onnx.exists():
        default_onnx.rename(onnx_path)

    print(f"[INFO] Saved ONNX to {onnx_path}")

    # ---- Fix IR Version (TensorRT cannot load IR ≥ 8) ----
    print("[INFO] Setting ONNX IR version → 7 (required for TensorRT)")
    m = onnx.load(str(onnx_path))
    m.ir_version = 7
    onnx.save(m, str(onnx_path))

    # ---- Optional Simplification ----
    if simplify:
        print("[INFO] Running onnxsim (simplification)...")
        sim_path = onnx_path.parent / "model_sim.onnx"

        cmd = [
            "onnxsim",
            str(onnx_path),
            str(sim_path),
            "--overwrite-input-shape",
            f"1,3,{imgsz},{imgsz}",
        ]
        print("[CMD]", " ".join(cmd))
        subprocess.run(cmd, check=True)

        print(f"[INFO] Simplified ONNX saved at: {sim_path}")

    # ---- Validate Model ----
    print("[INFO] Validating ONNX graph...")
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    print("[SUCCESS] ONNX graph is valid!")


def parse_args():
    parser = argparse.ArgumentParser(description="Export YOLO model to ONNX format")
    parser.add_argument("--model-path", type=str, default="models/latest.pt")
    parser.add_argument("--onnx-path", type=str, default="models/model.onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--no-dynamic", action="store_true")
    parser.add_argument("--no-simplify", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    export_to_onnx(
        model_path=args.model_path,
        onnx_path=args.onnx_path,
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=not args.no_dynamic,
        simplify=not args.no_simplify,
    )
