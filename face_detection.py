"""Face detection (SCRFD) and 106-point facial landmarks using the InsightFace buffalo_l models."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from inference import create_session, model_path

log = logging.getLogger(__name__)


@dataclass
class Detection:
    bbox: np.ndarray   # (4,) x1, y1, x2, y2 in frame pixels
    kps: np.ndarray    # (5, 2) left eye, right eye, nose, left mouth corner, right mouth corner
    score: float


def _ceil32(value: int) -> int:
    return int(np.ceil(value / 32.0) * 32)


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> List[int]:
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        overlap = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(overlap <= threshold)[0] + 1]
    return keep


class FaceDetector:
    """SCRFD-10G face detector (InsightFace ``det_10g.onnx``)."""

    STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2

    def __init__(self, preference: str = "auto", nms_threshold: float = 0.4) -> None:
        self.session, self.provider = create_session(model_path("detector"), preference)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        if len(self.output_names) != 9:
            raise RuntimeError("Unexpected detector model: expected 9 outputs (scores, boxes, keypoints).")
        self.nms_threshold = nms_threshold
        self._anchor_cache: dict = {}

    def _anchors(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        if key not in self._anchor_cache:
            grid = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
            centers = (grid * stride).reshape(-1, 2)
            self._anchor_cache[key] = np.repeat(centers, self.NUM_ANCHORS, axis=0)
        return self._anchor_cache[key]

    def detect(self, frame: np.ndarray, max_faces: int = 10, threshold: float = 0.5,
               det_size: int = 640) -> List[Detection]:
        height, width = frame.shape[:2]
        scale = det_size / float(max(height, width))
        new_w, new_h = max(32, int(round(width * scale))), max(32, int(round(height * scale)))
        canvas_w, canvas_h = _ceil32(new_w), _ceil32(new_h)
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = cv2.resize(frame, (new_w, new_h))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, (canvas_w, canvas_h), (127.5, 127.5, 127.5), swapRB=True)
        outputs = self.session.run(self.output_names, {self.input_name: blob})

        all_boxes, all_scores, all_kps = [], [], []
        for index, stride in enumerate(self.STRIDES):
            scores = outputs[index].reshape(-1)
            positions = np.where(scores >= threshold)[0]
            if positions.size == 0:
                continue
            box_pred = outputs[index + 3].reshape(-1, 4)[positions] * stride
            kps_pred = outputs[index + 6].reshape(-1, 10)[positions] * stride
            centers = self._anchors(canvas_h // stride, canvas_w // stride, stride)[positions]
            boxes = np.stack([centers[:, 0] - box_pred[:, 0], centers[:, 1] - box_pred[:, 1],
                              centers[:, 0] + box_pred[:, 2], centers[:, 1] + box_pred[:, 3]], axis=1)
            kps = (np.tile(centers, (1, 5)) + kps_pred).reshape(-1, 5, 2)
            all_boxes.append(boxes)
            all_scores.append(scores[positions])
            all_kps.append(kps)
        if not all_boxes:
            return []
        boxes = np.concatenate(all_boxes) / scale
        scores = np.concatenate(all_scores)
        kps = np.concatenate(all_kps) / scale
        keep = _nms(boxes, scores, self.nms_threshold)

        detections: List[Detection] = []
        for i in keep:
            box = boxes[i].astype(np.float32)
            box[[0, 2]] = np.clip(box[[0, 2]], 0, width - 1)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, height - 1)
            if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                continue
            detections.append(Detection(box, kps[i].astype(np.float32), float(scores[i])))
        detections.sort(key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]), reverse=True)
        return detections[:max_faces]


class LandmarkDetector:
    """106-point 2D facial landmarks (InsightFace ``2d106det.onnx``)."""

    INPUT_SIZE = 192

    def __init__(self, preference: str = "auto") -> None:
        self.session, self.provider = create_session(model_path("landmarks"), preference)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def predict(self, frame: np.ndarray, bbox: np.ndarray) -> Optional[np.ndarray]:
        size = self.INPUT_SIZE
        x1, y1, x2, y2 = [float(v) for v in bbox]
        box_w, box_h = x2 - x1, y2 - y1
        if box_w < 4 or box_h < 4:
            return None
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        scale = size / (max(box_w, box_h) * 1.5)
        matrix = np.array([[scale, 0, -cx * scale + size / 2.0],
                           [0, scale, -cy * scale + size / 2.0]], dtype=np.float32)
        crop = cv2.warpAffine(frame, matrix, (size, size), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(crop, 1.0, (size, size), (0.0, 0.0, 0.0), swapRB=True)
        prediction = self.session.run(self.output_names, {self.input_name: blob})[0][0].reshape(-1, 2)
        prediction = (prediction + 1.0) * (size // 2)
        inverse = cv2.invertAffineTransform(matrix)
        return (prediction @ inverse[:, :2].T + inverse[:, 2]).astype(np.float32)


# Index groups of the 106-point layout (verified visually against the model output).
LANDMARK_GROUPS = {
    "jaw": (range(0, 33), False),
    "eye_a": (range(35, 43), True),
    "eye_b": (range(89, 97), True),
    "brow_a": (range(43, 52), False),
    "brow_b": (range(97, 106), False),
    "nose": (range(72, 87), False),
    "mouth_outer": (range(52, 64), True),
    "mouth_inner": (range(64, 72), True),
}
