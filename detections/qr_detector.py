from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

try:
    from pyzbar import pyzbar
    _PYZBAR_OK = True
except ImportError:
    _PYZBAR_OK = False
    print("[QRDetector] pyzbar not installed — QR detection disabled")


@dataclass
class QRResult:
    data: str
    points: list
    bbox: tuple  # (x, y, w, h)


class QRDetector:
    def __init__(self, config: dict):
        self._interval = max(1, config.get("interval", 1))
        self._frame_count = 0
        self._cached: List[QRResult] = []

    @property
    def available(self) -> bool:
        return _PYZBAR_OK

    def detect(self, frame: np.ndarray) -> List[QRResult]:
        self._frame_count += 1
        if self._frame_count % self._interval != 0:
            return self._cached
        if not _PYZBAR_OK:
            return []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        codes = pyzbar.decode(gray)

        results: List[QRResult] = []
        for code in codes:
            if code.type != "QRCODE":
                continue
            pts = [(p.x, p.y) for p in code.polygon]
            r = code.rect
            results.append(QRResult(
                data=code.data.decode("utf-8", errors="replace"),
                points=pts,
                bbox=(r.left, r.top, r.width, r.height),
            ))

        self._cached = results
        return results

    def update_config(self, config: dict):
        self._interval = max(1, config.get("interval", 1))
