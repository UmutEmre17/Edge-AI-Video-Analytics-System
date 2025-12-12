import time
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

import pynvml

from inference.detector import Detector
from inference.tracker import ByteTrackLite
from inference.video_engine import VideoEngine
from api.schemas import DetectResponse, HealthResponse, MetricsResponse, BBox


# ---------------- GPU METRICS ----------------
pynvml.nvmlInit()
_gpu = pynvml.nvmlDeviceGetHandleByIndex(0)


def gpu_metrics():
    util = pynvml.nvmlDeviceGetUtilizationRates(_gpu)
    mem = pynvml.nvmlDeviceGetMemoryInfo(_gpu)
    return util.gpu, mem.used / (1024 * 1024)


# ---------------- APP ----------------
app = FastAPI(title="Edge AI Video Analytics")


print("[INFO] Loading TensorRT engine...")
detector = Detector(
    backend="tensorrt",
    model_path="models/model_int8.engine",
    input_size=640,
)

tracker = ByteTrackLite(iou_thres=0.3, max_age=10, min_hits=1)

engine = VideoEngine(
    detector=detector,
    tracker=tracker,
    detect_interval=5,
    drift_iou_thres=0.5,
    draw=False,
)

print("[INFO] Model loaded and ready.")


# ---------------- ROUTES ----------------
@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}


@app.post("/detect", response_model=DetectResponse)
async def detect(file: UploadFile = File(...)):
    image_bytes = await file.read()
    np_img = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    if frame is None:
        return JSONResponse(status_code=400, content={"error": "Invalid image"})

    t0 = time.perf_counter()
    tracks = engine.step(frame)
    infer_ms = (time.perf_counter() - t0) * 1000

    dets = [
        BBox(
            x1=t.bbox[0],
            y1=t.bbox[1],
            x2=t.bbox[2],
            y2=t.bbox[3],
            score=t.score,
            cls=t.cls,
            track_id=t.track_id,
        )
        for t in tracks
    ]

    return DetectResponse(detections=dets, inference_ms=infer_ms)


@app.get("/metrics", response_model=MetricsResponse)
def metrics():
    gpu_util, gpu_mem = gpu_metrics()
    t = detector.timing()

    return MetricsResponse(
        fps=engine.mean_fps(),
        pre_ms=t["pre_ms"],
        infer_ms=t["infer_ms"],
        post_ms=t["post_ms"],
        total_ms=t["total_ms"],
        gpu_util=gpu_util,
        gpu_mem_mb=gpu_mem,
    )
