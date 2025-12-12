import json
import time
import cv2
import numpy as np
from inference.detector import Detector
import pynvml

pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)

MODEL_PATH = "models/model_int8.engine"  # fp16 istersen değiştir
IMAGE_PATH = "datasets/VisDrone/val/images"
NUM_WARMUP = 10
NUM_RUNS = 50
INPUT_SIZE = 640


def get_gpu_stats():
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
    return {
        "gpu_util": util.gpu,
        "mem_used_mb": mem.used / 1024 / 1024,
    }


def main():
    det = Detector(
        backend="tensorrt",
        model_path=MODEL_PATH,
        input_size=INPUT_SIZE,
    )

    img = cv2.imread(f"{IMAGE_PATH}/0000001_02999_d_0000005.jpg")
    assert img is not None

    # 🔥 Warmup
    for _ in range(NUM_WARMUP):
        det(img)

    times = []
    gpu_utils = []
    mems = []

    for _ in range(NUM_RUNS):
        t0 = time.perf_counter()
        det(img)
        t1 = time.perf_counter()

        stats = get_gpu_stats()
        times.append((t1 - t0) * 1000)
        gpu_utils.append(stats["gpu_util"])
        mems.append(stats["mem_used_mb"])

    result = {
        "backend": "TensorRT INT8",
        "runs": NUM_RUNS,
        "latency_ms": {
            "avg": float(np.mean(times)),
            "p50": float(np.percentile(times, 50)),
            "p95": float(np.percentile(times, 95)),
        },
        "throughput_fps": float(1000.0 / np.mean(times)),
        "gpu_util_avg": float(np.mean(gpu_utils)),
        "gpu_mem_mb_avg": float(np.mean(mems)),
    }

    with open("benchmark_results.json", "w") as f:
        json.dump(result, f, indent=2)

    print("[SUCCESS] Benchmark completed")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
