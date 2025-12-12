# inference/tracker.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

# Detection dataclass'ını detector.py'den import ediyoruz
# (aynı modülde Detection varsa bu importu kaldırıp direkt kullanabilirsin)
from inference.detector import Detection


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    """IoU for two boxes in xyxy."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    if union <= 1e-9:
        return 0.0
    return float(inter / union)


def greedy_match_iou(
    det_boxes: np.ndarray,
    trk_boxes: np.ndarray,
    iou_thres: float,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Greedy matching by IoU.
    Returns:
      matches: list of (det_idx, trk_idx)
      unmatched_dets: list of det indices
      unmatched_trks: list of track indices
    """
    if det_boxes.size == 0 or trk_boxes.size == 0:
        return [], list(range(len(det_boxes))), list(range(len(trk_boxes)))

    ious = np.zeros((len(det_boxes), len(trk_boxes)), dtype=np.float32)
    for i in range(len(det_boxes)):
        for j in range(len(trk_boxes)):
            ious[i, j] = iou_xyxy(det_boxes[i], trk_boxes[j])

    matches: List[Tuple[int, int]] = []
    used_dets = set()
    used_trks = set()

    # sort pairs by IoU desc
    pairs = [(i, j, float(ious[i, j])) for i in range(len(det_boxes)) for j in range(len(trk_boxes))]
    pairs.sort(key=lambda x: x[2], reverse=True)

    for i, j, v in pairs:
        if v < iou_thres:
            break
        if i in used_dets or j in used_trks:
            continue
        used_dets.add(i)
        used_trks.add(j)
        matches.append((i, j))

    unmatched_dets = [i for i in range(len(det_boxes)) if i not in used_dets]
    unmatched_trks = [j for j in range(len(trk_boxes)) if j not in used_trks]
    return matches, unmatched_dets, unmatched_trks


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray          # xyxy float32
    cls: int
    score: float
    age: int = 0              # total frames since created
    time_since_update: int = 0  # frames since last matched
    hits: int = 1             # matched count

    def predict(self):
        """
        ByteTrack normalde Kalman ile predict eder.
        Biz 'light' versiyonda motion model kullanmıyoruz.
        İstersen sonraki iterasyonda constant-velocity ekleriz.
        """
        self.age += 1
        self.time_since_update += 1

    def update(self, det: Detection):
        self.bbox = np.array([det.x1, det.y1, det.x2, det.y2], dtype=np.float32)
        self.cls = int(det.cls)
        self.score = float(det.score)
        self.time_since_update = 0
        self.hits += 1
        self.age += 1


class ByteTrackLite:
    """
    ByteTrack benzeri basit tracker:
    - IoU association
    - max_age: kaç frame update görmezse track düşer
    - min_hits: track'i "confirmed" sayma eşiği (video_engine'de kullanacağız)
    """

    def __init__(
        self,
        iou_thres: float = 0.3,
        max_age: int = 30,
        min_hits: int = 2,
    ):
        self.iou_thres = float(iou_thres)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)

        self._next_id = 1
        self.tracks: List[Track] = []

    def reset(self):
        self._next_id = 1
        self.tracks = []

    def update(self, detections: List[Detection]) -> List[Track]:
        # 1) predict all tracks (no motion, just bookkeeping)
        for t in self.tracks:
            t.predict()

        dets = detections or []
        det_boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=np.float32) if dets else np.zeros((0, 4), dtype=np.float32)
        trk_boxes = np.array([t.bbox for t in self.tracks], dtype=np.float32) if self.tracks else np.zeros((0, 4), dtype=np.float32)

        matches, unmatched_dets, unmatched_trks = greedy_match_iou(det_boxes, trk_boxes, self.iou_thres)

        # 2) matched -> update track
        for det_i, trk_i in matches:
            self.tracks[trk_i].update(dets[det_i])

        # 3) unmatched detections -> create new tracks
        for det_i in unmatched_dets:
            d = dets[det_i]
            new_t = Track(
                track_id=self._next_id,
                bbox=np.array([d.x1, d.y1, d.x2, d.y2], dtype=np.float32),
                cls=int(d.cls),
                score=float(d.score),
            )
            self._next_id += 1
            self.tracks.append(new_t)

        # 4) prune old tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        return self.tracks

    def confirmed_tracks(self) -> List[Track]:
        """min_hits üstü track'leri döndür."""
        return [t for t in self.tracks if t.hits >= self.min_hits and t.time_since_update == 0]
