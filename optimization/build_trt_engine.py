#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.INFO)


def build_engine(
    onnx_path: str,
    out_path: str,
    fp16: bool = False,
    int8: bool = False,
    calib_cache: str = None,
    input_name: str = "images",
    input_size: int = 640,
    batch_size: int = 1,
    workspace_gb: int = 4,
):
    print(f"[INFO] Loading ONNX: {onnx_path}")

    builder = trt.Builder(TRT_LOGGER)
    explicit_batch = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(explicit_batch)
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            print("[ERROR] ONNX parsing failed")
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            return

    # Input sanity
    inp = network.get_input(0)
    inp.name = input_name
    inp.shape = (batch_size, 3, input_size, input_size)

    # Ensure outputs exist
    if network.num_outputs == 0:
        last = network.get_layer(network.num_layers - 1)
        network.mark_output(last.get_output(0))
        print("[WARN] Network had no outputs → last layer marked as output")

    config = builder.create_builder_config()

    try:
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE, workspace_gb * 1024**3
        )
    except Exception:
        config.max_workspace_size = workspace_gb * 1024**3

    # Precision flags
    if fp16:
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("[INFO] FP16 enabled")

    if int8:
        if not calib_cache:
            raise ValueError("INT8 requested but --calib cache not provided")

        config.set_flag(trt.BuilderFlag.INT8)
        print("[INFO] INT8 enabled")
        print(f"[INFO] Using calibration cache: {calib_cache}")

        class CacheCalibrator(trt.IInt8EntropyCalibrator2):
            def __init__(self, cache_file):
                super().__init__()
                self.cache_file = cache_file

            def get_batch_size(self):
                return batch_size

            def get_batch(self, names):
                return None  # cache-only mode

            def read_calibration_cache(self):
                with open(self.cache_file, "rb") as f:
                    return f.read()

            def write_calibration_cache(self, cache):
                pass

        config.int8_calibrator = CacheCalibrator(calib_cache)

    # Optimization profile (static)
    profile = builder.create_optimization_profile()
    shape = (batch_size, 3, input_size, input_size)
    profile.set_shape(input_name, shape, shape, shape)
    config.add_optimization_profile(profile)

    print("[INFO] Building TensorRT engine… this may take a while")

    try:
        serialized = builder.build_serialized_network(network, config)
    except Exception:
        print("[ERROR] build_serialized_network failed")
        return

    if serialized is None:
        print("[ERROR] Engine build failed")
        return

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(serialized)

    print(f"[SUCCESS] TensorRT engine saved → {out_path}")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--calib", type=str, default=None)
    ap.add_argument("--input-name", default="images")
    ap.add_argument("--input-size", type=int, default=640)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--workspace-gb", type=int, default=4)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_engine(
        onnx_path=args.onnx,
        out_path=args.out,
        fp16=args.fp16,
        int8=args.int8,
        calib_cache=args.calib,
        input_name=args.input_name,
        input_size=args.input_size,
        batch_size=args.batch,
        workspace_gb=args.workspace_gb,
    )
