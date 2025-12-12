# inference/video_engine.py
from __future__ import annotations

import time
from typing import List, Optional

import cv2
import numpy as np

from inference.detector import Detector, Detection
from inference.tracker import ByteTrackLite, Track, iou_xyxy


class VideoEngine:
    """
    Real-time video pipeline:
    Video -> Detector (periodic) -> Tracker -> Drift check -> Output
    """

    def __init__(
        self,
        detector: Detector,
        tracker: ByteTrackLite,
        detect_interval: int = 5,
        drift_iou_thres: float = 0.5,
        draw: bool = True,
    ):
        self.detector = detector
        self.tracker = tracker
        self.detect_interval = int(detect_interval)
        self.drift_iou_thres = float(drift_iou_thres)
        self.draw = draw

        self.frame_idx = 0
        self.fps_hist: List[float] = []
        self.last_ts = time.perf_counter()

    def _check_drift(
        self,
        detections: List[Detection],
        tracks: List[Track],
    ) -> bool:
        """
        If any confirmed track drifts too far from detections → re-detect.
        """
        if not detections or not tracks:
            return False

        det_boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in detections], dtype=np.float32)

        for t in tracks:
            trk_box = t.bbox
            ious = [iou_xyxy(trk_box, d) for d in det_boxes]
            if max(ious, default=0.0) < self.drift_iou_thres:
                return True
        return False

    def _draw(self, frame, tracks: List[Track]):
        for t in tracks:
            x1, y1, x2, y2 = map(int, t.bbox.tolist())
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"ID {t.track_id}",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

    def step(self, frame: np.ndarray) -> List[Track]:
        t0 = time.perf_counter()
        self.frame_idx += 1

        run_detector = (self.frame_idx % self.detect_interval == 0) or (len(self.tracker.tracks) == 0)

        detections: List[Detection] = []

        if run_detector:
            detections = self.detector(frame)
            tracks = self.tracker.update(detections)
        else:
            tracks = self.tracker.update([])

            # drift check
            if self._check_drift(detections, tracks):
                detections = self.detector(frame)
                tracks = self.tracker.update(detections)

        # FPS
        now = time.perf_counter()
        fps = 1.0 / max(now - self.last_ts, 1e-9)
        self.last_ts = now
        self.fps_hist.append(fps)

        if self.draw:
            self._draw(frame, tracks)

        return tracks

    def mean_fps(self) -> float:
        return float(np.mean(self.fps_hist)) if self.fps_hist else 0.0
