from dataclasses import dataclass
from typing import List

import cv2
import numpy as np


@dataclass
class MotionResult:
    x: int
    y: int
    w: int
    h: int


class MotionDetector:
    def __init__(self, config: dict):
        self._min_area = config.get("min_area", 5000)
        self._threshold = config.get("threshold", 35.0)
        self._weight = config.get("accumulate_weight", 0.15)
        self._skip_frames = max(1, config.get("skip_frames", 1))
        self._avg: np.ndarray | None = None
        self._frame_count = 0
        self._cached: List[MotionResult] = []

    def detect(self, frame: np.ndarray) -> List[MotionResult]:
        self._frame_count += 1
        if self._frame_count % self._skip_frames != 0:
            return self._cached

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)

        if self._avg is None:
            self._avg = blurred.copy()
            return []

        cv2.accumulateWeighted(blurred, self._avg, self._weight)
        delta = cv2.convertScaleAbs(blurred - self._avg)
        _, thresh = cv2.threshold(delta, self._threshold, 255, cv2.THRESH_BINARY)
        dilated = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        results: List[MotionResult] = []
        for c in contours:
            if cv2.contourArea(c) < self._min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            results.append(MotionResult(x=x, y=y, w=w, h=h))

        self._cached = results
        return results

    def reset(self):
        self._avg = None
        self._frame_count = 0
        self._cached = []

    def update_config(self, config: dict):
        self._min_area = config.get("min_area", 5000)
        self._threshold = config.get("threshold", 35.0)
        self._weight = config.get("accumulate_weight", 0.15)
        self._skip_frames = max(1, config.get("skip_frames", 1))
