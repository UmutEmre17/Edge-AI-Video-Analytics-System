import time
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
import cv2

import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # CUDA context init


# ----------------------------- Utils -----------------------------

def letterbox(
    img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    h, w = img.shape[:2]
    new_w, new_h = new_shape

    r = min(new_w / w, new_h / h)
    rw, rh = int(round(w * r)), int(round(h * r))

    resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)

    pad_w, pad_h = new_w - rw, new_h - rh
    pad_l, pad_t = pad_w // 2, pad_h // 2

    padded = cv2.copyMakeBorder(
        resized,
        pad_t, pad_h - pad_t,
        pad_l, pad_w - pad_l,
        cv2.BORDER_CONSTANT,
        value=color,
    )
    return padded, r, (pad_l, pad_t)


def xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    x, y, w, h = xywh.T
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)


def iou_xyxy(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = (box[2] - box[0]) * (box[3] - box[1])
    area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area1 + area2 - inter, 1e-9)


def nms_xyxy(boxes, scores, iou_thres=0.5, top_k=300):
    if boxes.size == 0:
        return []
    idxs = scores.argsort()[::-1][:top_k]
    keep = []

    while idxs.size:
        i = idxs[0]
        keep.append(i)
        if idxs.size == 1:
            break
        ious = iou_xyxy(boxes[i], boxes[idxs[1:]])
        idxs = idxs[1:][ious < iou_thres]
    return keep


# ----------------------------- Output -----------------------------

@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    cls: int


# ----------------------------- TensorRT Wrapper -----------------------------

class TRTSession:
    def __init__(self, engine_path: str):
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)

        with open(engine_path, "rb") as f:
            engine_bytes = f.read()

        self.engine = runtime.deserialize_cuda_engine(engine_bytes)
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.input_idx, self.output_idx = None, None
        for i in range(self.engine.num_bindings):
            if self.engine.binding_is_input(i):
                self.input_idx = i
            else:
                self.output_idx = i

        self.in_shape = tuple(self.engine.get_binding_shape(self.input_idx))
        self.out_shape = tuple(self.engine.get_binding_shape(self.output_idx))

        self.in_dtype = trt.nptype(self.engine.get_binding_dtype(self.input_idx))
        self.out_dtype = trt.nptype(self.engine.get_binding_dtype(self.output_idx))

        self.d_input = cuda.mem_alloc(
            int(np.prod(self.in_shape)) * np.dtype(self.in_dtype).itemsize
        )
        self.d_output = cuda.mem_alloc(
            int(np.prod(self.out_shape)) * np.dtype(self.out_dtype).itemsize
        )

        self.bindings = [None] * self.engine.num_bindings
        self.bindings[self.input_idx] = int(self.d_input)
        self.bindings[self.output_idx] = int(self.d_output)

        self.h_output = np.empty(self.out_shape, dtype=self.out_dtype)

    def infer(self, inp: np.ndarray) -> np.ndarray:
        # 🔥 CRITICAL: ensure contiguous memory for CUDA
        if not inp.flags['C_CONTIGUOUS']:
            inp = np.ascontiguousarray(inp)

        cuda.memcpy_htod_async(self.d_input, inp, self.stream)

        ok = self.context.execute_async_v2(
            bindings=self.bindings,
            stream_handle=self.stream.handle
        )
        if not ok:
            raise RuntimeError("TensorRT execution failed")

        cuda.memcpy_dtoh_async(self.h_output, self.d_output, self.stream)
        self.stream.synchronize()
        return self.h_output.copy()



# ----------------------------- Detector -----------------------------

class Detector:
    def __init__(
        self,
        backend: str,
        model_path: str,
        input_size: int = 640,
        conf_thres: float = 0.25,
        iou_thres: float = 0.5,
    ):
        assert backend == "tensorrt", "Only TensorRT backend supported"

        self.input_size = input_size
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        self.trt = TRTSession(model_path)

        self.stats = {"pre_ms": [], "infer_ms": [], "post_ms": [], "total_ms": []}

    # ✅ REQUIRED BY TESTS
    def warmup(self, iters: int = 10):
        dummy = np.zeros(self.trt.in_shape, dtype=np.float32)
        for _ in range(iters):
            _ = self.trt.infer(dummy)

    def _preprocess(self, frame):
        t0 = time.perf_counter()

        img, r, (px, py) = letterbox(frame, (self.input_size, self.input_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.expand_dims(np.transpose(img, (2, 0, 1)), 0).astype(np.float32)

        self.stats["pre_ms"].append((time.perf_counter() - t0) * 1000)
        return inp, {"r": r, "px": px, "py": py, "orig": frame.shape[:2]}

    def _postprocess(self, out, meta):
        t0 = time.perf_counter()

        out = out[0]
        xywh = out[:4].T
        scores_all = out[4:].T

        cls = scores_all.argmax(1)
        scores = scores_all[np.arange(len(cls)), cls]

        mask = scores >= self.conf_thres
        xywh, scores, cls = xywh[mask], scores[mask], cls[mask]

        boxes = xywh_to_xyxy(xywh)
        dets = []

        for c in np.unique(cls):
            idx = np.where(cls == c)[0]
            keep = nms_xyxy(boxes[idx], scores[idx], self.iou_thres)
            for k in keep:
                x1, y1, x2, y2 = boxes[idx[k]]
                x1 = (x1 - meta["px"]) / meta["r"]
                y1 = (y1 - meta["py"]) / meta["r"]
                x2 = (x2 - meta["px"]) / meta["r"]
                y2 = (y2 - meta["py"]) / meta["r"]

                h, w = meta["orig"]
                dets.append(
                    Detection(
                        float(np.clip(x1, 0, w)),
                        float(np.clip(y1, 0, h)),
                        float(np.clip(x2, 0, w)),
                        float(np.clip(y2, 0, h)),
                        float(scores[idx[k]]),
                        int(c),
                    )
                )

        self.stats["post_ms"].append((time.perf_counter() - t0) * 1000)
        return dets

    def __call__(self, frame):
        t0 = time.perf_counter()

        inp, meta = self._preprocess(frame)

        t1 = time.perf_counter()
        out = self.trt.infer(inp)
        self.stats["infer_ms"].append((time.perf_counter() - t1) * 1000)

        dets = self._postprocess(out, meta)
        self.stats["total_ms"].append((time.perf_counter() - t0) * 1000)
        return dets

    def timing(self):
        return {k: float(np.mean(v)) if v else 0.0 for k, v in self.stats.items()}
