# Edge AI Video Analytics System (TensorRT INT8)

This repository contains a full end-to-end Edge AI Computer Vision system developed as part of the **AI FAE CV Technical Assessment**.

The system covers:
- Model training
- Model optimization (ONNX → TensorRT FP16 & INT8)
- High-performance inference
- Detector + tracker fusion
- FastAPI deployment with Docker
- Performance benchmarking and monitoring

---

## Features

- **YOLO-based object detection**
- **TensorRT INT8 inference** with calibration
- **Real-time performance** (200+ FPS)
- **Custom inference engine**
- **Hybrid detector + tracker (ByteTrack-style)**
- **FastAPI REST API**
- **GPU-enabled Docker deployment**
- **Automated benchmarking**

---

## Model & Dataset

- **Model:** YOLO (Ultralytics)
- **Dataset:** VisDrone (subset)
- **Input Resolution:** 640×640

---

## Optimization Pipeline

1. PyTorch → ONNX export  
2. ONNX simplification  
3. TensorRT engine generation  
   - FP16  
   - INT8 (entropy calibration)  
4. Engine validation & benchmarking  

Generated models:

```
models/
├── model.onnx
├── model_sim.onnx
├── model_fp16.engine
├── model_int8.engine
└── calibration.cache
```

---

## Benchmark Results (INT8 TensorRT)

| Metric | Value |
|------|------|
| Avg Latency | **4.39 ms** |
| P50 Latency | 4.21 ms |
| P95 Latency | 5.11 ms |
| Throughput | **227 FPS** |
| GPU Utilization | 17.7% |
| GPU Memory | ~1 GB |

---

## Inference Example

```python
from inference.detector import Detector

det = Detector(
    backend="tensorrt",
    model_path="models/model_int8.engine"
)

detections = det(image)
```

---

## API Endpoints

| Endpoint | Method | Description |
|--------|-------|-------------|
| `/health` | GET | Health check |
| `/detect` | POST | Image detection |
| `/metrics` | GET | Latency & FPS stats |

---

## Docker Deployment

```bash
docker build -t edge-ai-api -f api/docker/Dockerfile .
docker run --gpus all -p 8000:8000 edge-ai-api
```

---

## Report

A detailed technical report is provided in **report.pdf**.

---

## Status

 Model trained  
 TensorRT INT8 optimized  
API deployed  
 Benchmarked  
 Production-ready  