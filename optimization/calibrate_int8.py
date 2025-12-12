import os
import glob
import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

import tensorrt as trt

# pycuda is required for calibrator device memory + memcpy
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401

try:
    import cv2
except Exception as e:
    raise ImportError(
        "OpenCV import failed. If you see libGL.so.1 errors inside a container, "
        "install: apt-get update && apt-get install -y libgl1 libglib2.0-0"
    ) from e


TRT_LOGGER = trt.Logger(trt.Logger.INFO)


def letterbox_bgr(
    img: np.ndarray,
    new_shape: int,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> np.ndarray:
    """YOLO-like letterbox resize keeping aspect ratio. Output: (new_shape, new_shape, 3) BGR uint8."""
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Invalid image with zero dimension.")

    r = min(new_shape / h, new_shape / w)
    nh, nw = int(round(h * r)), int(round(w * r))

    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((new_shape, new_shape, 3), color, dtype=np.uint8)

    top = (new_shape - nh) // 2
    left = (new_shape - nw) // 2
    out[top:top + nh, left:left + nw] = resized
    return out


def preprocess_to_nchw_fp32(img_path: str, input_size: int) -> np.ndarray:
    """
    Loads image, letterboxes to input_size, converts BGR->RGB, normalizes to [0,1],
    returns NCHW float32 (1,3,H,W) without batch expansion (caller stacks into batch).
    """
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Failed to read image: {img_path}")

    img = letterbox_bgr(img, input_size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    x = img.astype(np.float32) / 255.0  # HWC
    x = np.transpose(x, (2, 0, 1))      # CHW
    return x


class ImageBatcher:
    def __init__(self, image_paths: List[str], input_size: int, batch_size: int):
        self.image_paths = image_paths
        self.input_size = input_size
        self.batch_size = batch_size
        self.idx = 0

    def __len__(self) -> int:
        return len(self.image_paths)

    def next_batch(self) -> Optional[np.ndarray]:
        if self.idx >= len(self.image_paths):
            return None

        batch_paths = self.image_paths[self.idx:self.idx + self.batch_size]
        self.idx += self.batch_size

        batch = np.zeros((len(batch_paths), 3, self.input_size, self.input_size), dtype=np.float32)
        for i, p in enumerate(batch_paths):
            batch[i] = preprocess_to_nchw_fp32(p, self.input_size)

        return batch


class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    """
    TensorRT entropy calibrator reading image batches, providing device pointer to input.
    """

    def __init__(
        self,
        batcher: ImageBatcher,
        cache_file: str,
        input_name: str = "images",
    ):
        super().__init__()
        self.batcher = batcher
        self.cache_file = cache_file
        self.input_name = input_name

        # Allocate device memory for one max batch
        # NOTE: TRT calls get_batch_size() to know fixed batch. We keep it constant.
        self._batch_size = batcher.batch_size
        self._input_shape = (self._batch_size, 3, batcher.input_size, batcher.input_size)
        self._nbytes = int(np.prod(self._input_shape) * np.dtype(np.float32).itemsize)

        self._device_input = cuda.mem_alloc(self._nbytes)

        # Reset/ensure cache directory exists
        Path(cache_file).parent.mkdir(parents=True, exist_ok=True)

    def get_batch_size(self) -> int:
        return self._batch_size

    def get_batch(self, names):
        """
        Called by TRT repeatedly. Return list of device pointers for inputs.
        Return None to signal end of calibration.
        """
        batch = self.batcher.next_batch()
        if batch is None:
            return None

        # If last batch is smaller, pad to fixed batch_size (TRT expects fixed size here)
        if batch.shape[0] != self._batch_size:
            padded = np.zeros(self._input_shape, dtype=np.float32)
            padded[: batch.shape[0]] = batch
            batch = padded

        cuda.memcpy_htod(self._device_input, batch)
        return [int(self._device_input)]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                cache = f.read()
            print(f"[INFO] Using existing calibration cache: {self.cache_file}")
            return cache
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)
        print(f"[SUCCESS] Calibration cache saved: {self.cache_file}")


def force_network_outputs(network: trt.INetworkDefinition) -> None:
    """
    Ensure network has at least one output, and NEVER mark input as output.
    Some ONNX graphs can end up with outputs removed by mistake; we guard here.
    """
    if network.num_outputs > 0:
        # Ensure outputs are marked (they usually are)
        for i in range(network.num_outputs):
            _ = network.get_output(i)
        return

    # If no outputs exist, mark last layer output as network output
    if network.num_layers == 0:
        raise RuntimeError("Parsed network has 0 layers and 0 outputs. ONNX parse failed?")

    last = network.get_layer(network.num_layers - 1)
    if last.num_outputs == 0:
        raise RuntimeError("Last layer has no outputs; cannot mark output for calibration.")
    network.mark_output(last.get_output(0))
    print("[WARN] Network had no outputs; marked last layer output(0) as network output.")


def build_int8_calibration_engine(
    onnx_path: str,
    cache_file: str,
    image_glob: str,
    num_images: int,
    input_name: str,
    input_size: int,
    batch_size: int,
    workspace_gb: int = 4,
) -> None:
    # 1) Collect images
    paths = sorted(glob.glob(image_glob))
    if not paths:
        raise FileNotFoundError(f"No images found for glob: {image_glob}")

    if num_images > 0:
        paths = paths[:num_images]

    print(f"[INFO] Using {len(paths)} calibration images")
    print(f"[INFO] ONNX: {onnx_path}")
    print(f"[INFO] Cache: {cache_file}")
    print(f"[INFO] Batch: {batch_size}, Input: {input_name} -> 1x3x{input_size}x{input_size}")

    batcher = ImageBatcher(paths, input_size=input_size, batch_size=batch_size)
    calibrator = EntropyCalibrator(batcher=batcher, cache_file=cache_file, input_name=input_name)

    # 2) Parse ONNX
    builder = trt.Builder(TRT_LOGGER)
    explicit_batch = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(explicit_batch)
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(onnx_path, "rb") as f:
        ok = parser.parse(f.read())
    if not ok:
        print("[ERROR] ONNX parse failed. Listing errors:")
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise RuntimeError("ONNX parse failed.")

    # 3) Name/shape sanity
    in0 = network.get_input(0)
    in0.name = input_name  # ensure expected name
    # Static calibration shape
    in0.shape = (batch_size, 3, input_size, input_size)

    # Ensure outputs exist (and DO NOT mark input as output)
    force_network_outputs(network)

    # 4) Builder config
    config = builder.create_builder_config()
    try:
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * 1024**3)
    except Exception:
        # Older TRT fallback
        config.max_workspace_size = workspace_gb * 1024**3  # type: ignore

    config.set_flag(trt.BuilderFlag.INT8)
    config.int8_calibrator = calibrator

    # Optional: enable FP16 kernels while calibrating (can speed up build)
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    # Create optimization profile (required for explicit batch in many cases)
    profile = builder.create_optimization_profile()
    # Calibration uses fixed shape; set min=opt=max
    profile.set_shape(input_name,
                      (batch_size, 3, input_size, input_size),
                      (batch_size, 3, input_size, input_size),
                      (batch_size, 3, input_size, input_size))
    config.add_optimization_profile(profile)

    print("[INFO] Running calibration to generate cache...")

    # 5) Build serialized engine (preferred)
    serialized = None
    try:
        serialized = builder.build_serialized_network(network, config)
    except Exception:
        # TRT < 8.4 fallback
        engine = builder.build_engine(network, config)
        if engine is None:
            raise RuntimeError("Calibration engine build failed.")
        # Trigger calibration by creating context
        _ = engine.create_execution_context()
        return

    if serialized is None:
        raise RuntimeError("Calibration engine build failed (serialized network returned None).")

    # Deserializing triggers calibration cache write
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized)
    if engine is None:
        raise RuntimeError("Failed to deserialize calibration engine.")
    _ = engine.create_execution_context()
    print("[SUCCESS] Calibration engine built; cache should be written.")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=str, default="models/model_sim.onnx", help="Path to simplified ONNX model")
    ap.add_argument("--images", type=str, required=True, help="Glob for calibration images (e.g. datasets/.../*.jpg)")
    ap.add_argument("--cache", type=str, default="models/calibration.cache", help="Output cache path")
    ap.add_argument("--num", type=int, default=300, help="Number of images to use (0=all)")
    ap.add_argument("--batch", type=int, default=8, help="Batch size for calibration")
    ap.add_argument("--input-name", type=str, default="images", help="Model input tensor name")
    ap.add_argument("--input-size", type=int, default=640, help="Input resolution (square)")
    ap.add_argument("--workspace-gb", type=int, default=4, help="Builder workspace size (GB)")
    return ap.parse_args()


def main():
    args = parse_args()
    build_int8_calibration_engine(
        onnx_path=args.onnx,
        cache_file=args.cache,
        image_glob=args.images,
        num_images=args.num,
        input_name=args.input_name,
        input_size=args.input_size,
        batch_size=args.batch,
        workspace_gb=args.workspace_gb,
    )


if __name__ == "__main__":
    main()