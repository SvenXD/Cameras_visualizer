import threading
from dataclasses import dataclass, field
import numpy as np
import cv2
from config import (
    PANEL_W, BTN_H, BTN_MARGIN, CANVAS_W, CANVAS_H, INTERP_OPTIONS,
    SETTINGS_H, CROPS_H,
    MOTION_MIN_AREA, MOTION_THRESHOLD, MOTION_WEIGHT, MOTION_SKIP,
    CONF_DEFAULT_PCT,
)

DETECTION_BUTTONS = [
    ("Concentrics", "show_concentrics"),
    ("Valves",      "show_valves"),
    ("Hazmat",      "show_hazmat"),
    ("Motion",      "show_motion"),
    ("QR",          "show_qr"),
    ("C: B&W",      "concentric_bw"),
    ("H: Label",    "hazmat_labeled"),
    ("M.Cfg",       "motion_settings_open"),
]

_SLIDER_ROWS = [
    ("Min Area",      "motion_min_area",   100,  50000, False),
    ("Threshold",     "motion_threshold",    1,    100, False),
    ("Accum.Weight",  "motion_weight",       1,     99, True),   # display /100
    ("Skip Frames",   "motion_skip",         1,     10, False),
    ("Confidence %",  "conf_threshold",     10,     90, False),
]


@dataclass
class UIState:
    interp_idx:           int  = 1
    show_concentrics:     bool = True
    show_valves:          bool = True
    show_hazmat:          bool = True
    show_motion:          bool = True
    show_qr:              bool = True
    concentric_bw:        bool = False   # False = color model, True = B&W model
    hazmat_labeled:       bool = True    # True = class names, False = generic "HAZMAT"
    motion_settings_open: bool = False
    conf_threshold:       int  = CONF_DEFAULT_PCT  # 10–90, used as /100 float
    motion_min_area:      int  = MOTION_MIN_AREA
    motion_threshold:     int  = MOTION_THRESHOLD
    motion_weight:        int  = MOTION_WEIGHT
    motion_skip:          int  = MOTION_SKIP
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def get_interp(self) -> int:
        with self._lock:
            return self.interp_idx

    def set_interp(self, idx: int) -> None:
        with self._lock:
            self.interp_idx = idx

    def get_show(self, key: str) -> bool:
        with self._lock:
            return getattr(self, key)

    def toggle(self, key: str) -> bool:
        with self._lock:
            val = not getattr(self, key)
            setattr(self, key, val)
            return val

    def get_motion_config(self) -> dict:
        with self._lock:
            return {
                "min_area":           self.motion_min_area,
                "threshold":          self.motion_threshold,
                "accumulate_weight":  self.motion_weight / 100.0,
                "skip_frames":        self.motion_skip,
            }

    def set_motion_param(self, key: str, value: int) -> None:
        with self._lock:
            setattr(self, key, value)

    def get_conf_threshold(self) -> float:
        with self._lock:
            return self.conf_threshold / 100.0


def draw_button_bar(canvas: np.ndarray, state: UIState) -> list:
    """
    Draw button bar on the bottom BTN_H rows of canvas.
    Left half: 4 interpolation buttons. Right half: 5 model/settings buttons.
    Returns list of (x1, y1, x2, y2, action_key).
    """
    canvas_h, canvas_w = canvas.shape[:2]
    panel_w    = canvas_w // 2
    extra      = CROPS_H + (SETTINGS_H if state.motion_settings_open else 0)
    bar_y      = canvas_h - BTN_H - extra
    interp_idx = state.get_interp()

    # Separator only through video + button area, not crops/settings
    cv2.line(canvas, (panel_w, 0), (panel_w, bar_y + BTN_H), (80, 80, 80), 2)

    rects = []

    # ── Left zone: 4 interpolation buttons ────────────────────────────────
    n     = len(INTERP_OPTIONS)
    btn_w = (panel_w - BTN_MARGIN * (n + 1)) // n

    for i, (name, _) in enumerate(INTERP_OPTIONS):
        x1 = BTN_MARGIN + i * (btn_w + BTN_MARGIN)
        y1 = bar_y + BTN_MARGIN // 2
        x2 = x1 + btn_w
        y2 = bar_y + BTN_H - BTN_MARGIN // 2

        active = (i == interp_idx)
        color  = (0, 200, 80) if active else (60, 60, 60)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (180, 180, 180), 1)

        txt_color = (0, 0, 0) if active else (200, 200, 200)
        (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        tx = x1 + (btn_w - tw) // 2
        ty = y1 + (BTN_H - BTN_MARGIN - th) // 2 + th
        cv2.putText(canvas, name, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, txt_color, 1, cv2.LINE_AA)
        rects.append((x1, y1, x2, y2, f"interp_{i}"))

    # ── Right zone: 5 detection/settings buttons ───────────────────────────
    n     = len(DETECTION_BUTTONS)
    btn_w = (panel_w - BTN_MARGIN * (n + 1)) // n

    for i, (label, key) in enumerate(DETECTION_BUTTONS):
        x1 = panel_w + BTN_MARGIN + i * (btn_w + BTN_MARGIN)
        y1 = bar_y + BTN_MARGIN // 2
        x2 = x1 + btn_w
        y2 = bar_y + BTN_H - BTN_MARGIN // 2

        active = state.get_show(key)
        if key == "concentric_bw":
            bg_col = (80, 80, 80) if active else (0, 140, 180)   # grey=BW, teal=Color
            txt    = "C: B&W" if active else "C: Color"
            tc     = (220, 220, 220) if active else (0, 0, 0)
        elif key == "hazmat_labeled":
            bg_col = (0, 160, 60) if active else (0, 100, 200)   # green=labeled, orange=unlabeled
            txt    = "H: Label" if active else "H: Unlbl"
            tc     = (0, 0, 0)
        elif key == "motion_settings_open":
            bg_col = (160, 80, 0) if active else (60, 60, 60)
            txt    = label
            tc     = (0, 0, 0) if active else (180, 180, 180)
        else:
            bg_col = (0, 180, 60) if active else (60, 60, 60)
            txt    = label + ("  ON" if active else "  OFF")
            tc     = (0, 0, 0) if active else (180, 180, 180)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_col, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (180, 180, 180), 1)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        tx = x1 + (btn_w - tw) // 2
        ty = y1 + (BTN_H - BTN_MARGIN - th) // 2 + th
        cv2.putText(canvas, txt, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, tc, 1, cv2.LINE_AA)
        rects.append((x1, y1, x2, y2, key))

    return rects


def draw_settings_panel(canvas: np.ndarray, state: UIState) -> list:
    """
    Draw the motion detection settings panel at the bottom of canvas.
    Returns list of (x1, y1, x2, y2, param_key, min_val, max_val) for slider hit detection.
    """
    canvas_h, canvas_w = canvas.shape[:2]
    panel_y = canvas_h - SETTINGS_H

    # Dark background
    cv2.rectangle(canvas, (0, panel_y), (canvas_w, canvas_h), (25, 25, 25), -1)
    cv2.line(canvas, (0, panel_y), (canvas_w, panel_y), (80, 80, 80), 1)

    # Header
    cv2.putText(canvas, "Detection Settings", (10, panel_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    slider_rects = []
    label_x  = 10
    track_x0 = 200
    track_x1 = canvas_w - 120
    track_w  = track_x1 - track_x0
    row_h    = 30

    for row_i, (label, key, v_min, v_max, scale100) in enumerate(_SLIDER_ROWS):
        row_y = panel_y + 30 + row_i * row_h + row_h // 2

        # Label
        cv2.putText(canvas, label, (label_x, row_y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

        # Track background
        ty0 = row_y - 6
        ty1 = row_y + 10
        cv2.rectangle(canvas, (track_x0, ty0), (track_x1, ty1), (55, 55, 55), -1)
        cv2.rectangle(canvas, (track_x0, ty0), (track_x1, ty1), (90, 90, 90), 1)

        # Fill
        val = getattr(state, key)
        ratio = (val - v_min) / max(v_max - v_min, 1)
        fill_x = track_x0 + int(ratio * track_w)
        if fill_x > track_x0:
            cv2.rectangle(canvas, (track_x0, ty0), (fill_x, ty1), (0, 140, 255), -1)

        # Value label
        display = f"{val / 100:.2f}" if scale100 else str(val)
        cv2.putText(canvas, display, (track_x1 + 8, row_y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)

        slider_rects.append((track_x0, ty0, track_x1, ty1, key, v_min, v_max))

    return slider_rects


def mouse_callback(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    state: UIState = param["state"]

    # Check slider rects first (settings panel)
    for (x1, y1, x2, y2, key, v_min, v_max) in param.get("slider_rects", []):
        if x1 <= x <= x2 and y1 <= y <= y2:
            ratio = (x - x1) / max(x2 - x1, 1)
            new_val = int(v_min + ratio * (v_max - v_min))
            new_val = max(v_min, min(v_max, new_val))
            state.set_motion_param(key, new_val)
            return

    # Check button rects
    for (x1, y1, x2, y2, action_key) in param["rects"]:
        if x1 <= x <= x2 and y1 <= y <= y2:
            if action_key.startswith("interp_"):
                idx = int(action_key.split("_")[1])
                state.set_interp(idx)
                print(f"Interpolacion: {INTERP_OPTIONS[idx][0]}")
            else:
                val = state.toggle(action_key)
                print(f"{action_key}: {'ON' if val else 'OFF'}")
            break
