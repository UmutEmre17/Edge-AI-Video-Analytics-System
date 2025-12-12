from typing import List
from pydantic import BaseModel


class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    cls: int
    track_id: int | None = None


class DetectResponse(BaseModel):
    detections: List[BBox]
    inference_ms: float


class HealthResponse(BaseModel):
    status: str


class MetricsResponse(BaseModel):
    fps: float
    pre_ms: float
    infer_ms: float
    post_ms: float
    total_ms: float
    gpu_util: float
    gpu_mem_mb: float
