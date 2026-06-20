import queue
import threading
import time as _time
from dataclasses import dataclass, field

import numpy as np
import cv2
import torch
from ultralytics import YOLO

from config import (
    PANEL_W, PANEL_H,
    CONCENTRIC_MODEL_COLOR, CONCENTRIC_MODEL_BW, VALVE_MODEL, HAZMAT_MODEL,
    CONF_THRESHOLD,
    CONCENTRIC_CLASSES, VALVE_CLASSES, HAZMAT_CLASSES,
    CONCENTRIC_COLORS, VALVE_COLORS, HAZMAT_COLORS,
    MOTION_MIN_AREA, MOTION_THRESHOLD, MOTION_WEIGHT, MOTION_SKIP,
    CROPS_H, CROP_TTL,
)

CROP_TYPES = ["Concentrics", "Valves", "Hazmat", "QR"]
_CROP_PAD  = 20   # pixels of padding around each detected bounding box

from detections.motion_detector import MotionDetector, MotionResult
from detections.qr_detector import QRDetector, QRResult


def _resize_fill(img: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Scale-to-fill: zoom+center-crop so output is exactly out_w×out_h, no black bars."""
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)
    scale = max(out_w / w, out_h / h)
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0 = (nw - out_w) // 2
    y0 = (nh - out_h) // 2
    return resized[y0:y0 + out_h, x0:x0 + out_w].copy()


def _resize_fit(img: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Scale-to-fit: letterbox so entire image is visible, centered on black."""
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)
    scale = min(out_w / w, out_h / h)
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    x0 = (out_w - nw) // 2
    y0 = (out_h - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def get_device() -> str:
    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    print(f"Dispositivo: {dev.upper()}")
    return dev


def load_models(device: str) -> dict:
    print("Cargando modelos YOLO...")
    loaded = {}
    specs = [
        ("Concentrics_Color", CONCENTRIC_MODEL_COLOR, CONCENTRIC_CLASSES, CONCENTRIC_COLORS),
        ("Concentrics_BW",    CONCENTRIC_MODEL_BW,    CONCENTRIC_CLASSES, CONCENTRIC_COLORS),
        ("Valves",            VALVE_MODEL,            VALVE_CLASSES,      VALVE_COLORS),
        ("Hazmat",            HAZMAT_MODEL,           HAZMAT_CLASSES,     HAZMAT_COLORS),
    ]
    for name, path, classes, colors in specs:
        if not path.exists():
            print(f"  [!] {name}: no encontrado en {path}")
            continue
        model = YOLO(str(path), task="detect")
        dummy = np.zeros((32, 32, 3), dtype=np.uint8)
        model(dummy, conf=CONF_THRESHOLD, verbose=False, device=device)
        loaded[name] = {"model": model, "classes": classes, "colors": colors}
        print(f"  [OK] {name} cargado")
    return loaded


def draw_detections(frame: np.ndarray, results, classes: list, colors: list,
                    conf_thresh: float = CONF_THRESHOLD) -> tuple:
    count = 0
    for box in results[0].boxes:
        conf = float(box.conf)
        if conf < conf_thresh:
            continue
        count += 1
        cls_id = int(box.cls)
        label  = classes[cls_id]
        color  = colors[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        tag = f"{label}  {conf*100:.0f}%"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        tag_y = max(y1 - 8, th + 4)
        cv2.rectangle(frame, (x1, tag_y - th - 4), (x1 + tw + 8, tag_y + 4), color, -1)
        cv2.putText(frame, tag, (x1 + 3, tag_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
    return frame, count


def draw_motion_overlays(frame: np.ndarray, boxes: list) -> np.ndarray:
    _ORANGE = (0, 140, 255)
    overlay = frame.copy()
    for mr in boxes:
        x, y, w, h = mr.x, mr.y, mr.w, mr.h
        # Semi-transparent fill
        cv2.rectangle(overlay, (x, y), (x + w, y + h), _ORANGE, -1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        overlay = frame.copy()

        # Dashed border
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
            dx, dy = bx - ax, by - ay
            length = max(abs(dx), abs(dy))
            steps  = max(length // 10, 1)
            for s in range(0, steps, 2):
                t0, t1 = s / steps, min((s + 1) / steps, 1.0)
                p0 = (int(ax + dx * t0), int(ay + dy * t0))
                p1 = (int(ax + dx * t1), int(ay + dy * t1))
                cv2.line(frame, p0, p1, _ORANGE, 2)

        # Label
        tag = "MOTION"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        tag_y = max(y - 6, th + 4)
        cv2.rectangle(frame, (x, tag_y - th - 4), (x + tw + 6, tag_y + 4), _ORANGE, -1)
        cv2.putText(frame, tag, (x + 3, tag_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    return frame


def draw_qr_overlays(frame: np.ndarray, results: list) -> np.ndarray:
    _GREEN = (0, 220, 60)
    for qr in results:
        if len(qr.points) >= 4:
            pts = np.array(qr.points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], isClosed=True, color=_GREEN, thickness=2)

        x, y, w, h = qr.bbox
        text = qr.data[:30]
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        tag_y = max(y - 6, th + 4)
        cv2.rectangle(frame, (x, tag_y - th - 4), (x + tw + 6, tag_y + 4), _GREEN, -1)
        cv2.putText(frame, text, (x + 3, tag_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


@dataclass
class AnnotatedFrame:
    image:           np.ndarray
    detection_count: int
    active_models:   str
    motion_count:    int  = 0
    qr_count:        int  = 0
    # {type_name: (crop_bgr, label_str)} — only populated when detection happens this frame
    new_crops:       dict = field(default_factory=dict)


def render_camera_panel(af: AnnotatedFrame,
                         out_w: int = PANEL_W, out_h: int = PANEL_H) -> np.ndarray:
    panel = _resize_fill(af.image, out_w, out_h)

    cv2.rectangle(panel, (0, 0), (out_w, 28), (0, 0, 0), -1)
    info = f"Activos: {af.active_models or 'ninguno'}  |  Det: {af.detection_count}"
    if af.motion_count:
        info += f"  Motion: {af.motion_count}"
    if af.qr_count:
        info += f"  QR: {af.qr_count}"
    cv2.putText(panel, info, (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)
    return panel


def render_crops_panel(last_crops: dict, now: float,
                        out_w: int, crops_h: int = CROPS_H) -> np.ndarray:
    """
    Renders a horizontal strip with one thumbnail slot per CROP_TYPES entry.
    last_crops: {type_name: (crop_bgr, timestamp, label_str)}
    Each thumbnail fills its slot edge-to-edge (crop-to-fill, no black bars).
    """
    panel = np.zeros((crops_h, out_w, 3), dtype=np.uint8)
    cv2.line(panel, (0, 0), (out_w, 0), (60, 60, 60), 1)

    n      = len(CROP_TYPES)
    slot_w = out_w // n

    _HEADER_COLORS = {
        "Concentrics": (0, 255, 100),
        "Valves":      (0, 100, 255),
        "Hazmat":      (0, 120, 255),
        "QR":          (0, 220, 60),
    }
    HDR_H  = 18  # pixels reserved for header text at top
    FOOT_H = 18  # pixels reserved for footer text + TTL bar at bottom

    for i, dtype in enumerate(CROP_TYPES):
        x0 = i * slot_w
        x1 = (i + 1) * slot_w if i < n - 1 else out_w
        sw = x1 - x0

        if i > 0:
            cv2.line(panel, (x0, 0), (x0, crops_h), (50, 50, 50), 1)

        hdr_col = _HEADER_COLORS.get(dtype, (180, 180, 180))

        if dtype not in last_crops:
            cv2.putText(panel, dtype, (x0 + 4, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, hdr_col, 1, cv2.LINE_AA)
            cv2.putText(panel, "---", (x0 + sw // 2 - 10, crops_h // 2 + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (45, 45, 45), 1, cv2.LINE_AA)
            continue

        crop, ts, label = last_crops[dtype]
        age = now - ts

        # Thumbnail: fit entire crop into slot (no clipping, full detection visible)
        th_y0 = HDR_H
        th_h  = crops_h - HDR_H - FOOT_H
        th_w  = sw
        thumb = _resize_fit(crop, th_w, th_h)
        panel[th_y0:th_y0 + th_h, x0:x0 + th_w] = thumb

        # Header overlay (semi-transparent dark strip)
        cv2.rectangle(panel, (x0, 0), (x1, HDR_H), (0, 0, 0), -1)
        cv2.putText(panel, dtype, (x0 + 4, 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, hdr_col, 1, cv2.LINE_AA)

        # Footer overlay
        foot_y = crops_h - FOOT_H
        cv2.rectangle(panel, (x0, foot_y), (x1, crops_h), (0, 0, 0), -1)
        age_str = "NOW" if age < 1 else f"{age:.0f}s ago"
        info    = f"{label[:22]}  {age_str}"
        cv2.putText(panel, info, (x0 + 4, foot_y + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, (160, 160, 160), 1, cv2.LINE_AA)

        # TTL countdown bar
        ratio = max(0.0, 1.0 - age / CROP_TTL)
        bar_x1 = x0 + int(sw * ratio)
        if bar_x1 > x0:
            cv2.rectangle(panel, (x0, crops_h - 4), (bar_x1, crops_h),
                          (0, int(80 + 120 * ratio), 40), -1)

    return panel


class CameraStreamThread(threading.Thread):
    """
    Receives the robot's MJPEG-over-RTP/UDP camera stream using GStreamer
    (gi.repository.Gst) and pushes raw BGR frames into out_queue.

    GStreamer pipeline (receive side):
      udpsrc port=<camera_port>
        ! application/x-rtp,media=video,payload=26,encoding-name=JPEG
        ! rtpjpegdepay ! jpegdec ! videoconvert
        ! video/x-raw,format=BGR
        ! appsink name=sink
    """
    def __init__(self, camera_port: int,
                 out_queue: queue.Queue,
                 stop_event: threading.Event,
                 reconnect_delay: float = 3.0):
        super().__init__(name="CameraStream", daemon=True)
        self.camera_port     = camera_port
        self.out_queue       = out_queue
        self.stop_event      = stop_event
        self.reconnect_delay = reconnect_delay

    def run(self) -> None:
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        from gi.repository import Gst, GstApp  # noqa: F401 — GstApp registers AppSink type
        Gst.init(None)

        # 4 MB socket buffer absorbs WiFi jitter bursts.
        # rtpjitterbuffer reorders out-of-order RTP packets before depay.
        # drop-on-latency evicts old packets rather than stalling.
        pipeline_str = (
            f"udpsrc port={self.camera_port} buffer-size=4194304 "
            "! application/x-rtp,media=video,payload=26,encoding-name=JPEG "
            "! rtpjitterbuffer latency=200 drop-on-latency=true "
            "! rtpjpegdepay ! jpegdec ! videoconvert "
            "! video/x-raw,format=BGR "
            "! queue max-size-buffers=3 leaky=downstream "
            "! appsink name=sink emit-signals=false sync=false "
            "max-buffers=2 drop=true"
        )

        import time as _time

        def _start_pipeline():
            pl  = Gst.parse_launch(pipeline_str)
            pl.set_state(Gst.State.PLAYING)
            return pl, pl.get_by_name("sink"), pl.get_bus()

        print(f"[CameraStream] Escuchando RTP en puerto {self.camera_port}...", flush=True)
        pipeline, sink, bus = _start_pipeline()
        last_frame_ts = _time.monotonic()
        STALL_TIMEOUT = 4.0  # seconds without a frame → restart pipeline

        try:
            while not self.stop_event.is_set():
                msg = bus.poll(Gst.MessageType.ERROR | Gst.MessageType.EOS, 0)
                if msg is not None:
                    if msg.type == Gst.MessageType.ERROR:
                        err, dbg = msg.parse_error()
                        print(f"[CameraStream] Error GStreamer: {err} — {dbg}", flush=True)
                    # Restart pipeline on error/EOS
                    pipeline.set_state(Gst.State.NULL)
                    pipeline.get_state(Gst.CLOCK_TIME_NONE)
                    if self.stop_event.is_set():
                        break
                    print("[CameraStream] Reiniciando pipeline...", flush=True)
                    pipeline, sink, bus = _start_pipeline()
                    last_frame_ts = _time.monotonic()
                    continue

                sample = sink.emit("try-pull-sample", 50_000_000)
                if sample is None:
                    # Watchdog: restart if pipeline stalled for too long
                    if _time.monotonic() - last_frame_ts > STALL_TIMEOUT:
                        print("[CameraStream] Sin frames — reiniciando pipeline...", flush=True)
                        pipeline.set_state(Gst.State.NULL)
                        pipeline.get_state(Gst.CLOCK_TIME_NONE)
                        pipeline, sink, bus = _start_pipeline()
                        last_frame_ts = _time.monotonic()
                    continue

                last_frame_ts = _time.monotonic()
                buf  = sample.get_buffer()
                caps = sample.get_caps().get_structure(0)
                w    = caps.get_value("width")
                h    = caps.get_value("height")

                ok, info = buf.map(Gst.MapFlags.READ)
                if ok:
                    frame = np.frombuffer(info.data, dtype=np.uint8) \
                              .reshape((h, w, 3)).copy()
                    buf.unmap(info)
                    try:
                        self.out_queue.put_nowait(frame)
                    except queue.Full:
                        pass
        finally:
            pipeline.set_state(Gst.State.NULL)
            pipeline.get_state(Gst.CLOCK_TIME_NONE)

        print("[CameraStream] Hilo terminado.", flush=True)


class InferenceThread(threading.Thread):
    def __init__(self, models: dict,
                 in_queue: queue.Queue,
                 out_queue: queue.Queue,
                 stop_event: threading.Event,
                 ui_state,
                 device: str):
        super().__init__(name="Inference", daemon=True)
        self.models     = models
        self.in_queue   = in_queue
        self.out_queue  = out_queue
        self.stop_event = stop_event
        self.ui_state   = ui_state
        self.device     = device

    def run(self) -> None:
        print("[Inference] Hilo iniciado.")
        motion_cfg = {
            "min_area":          MOTION_MIN_AREA,
            "threshold":         MOTION_THRESHOLD,
            "accumulate_weight": MOTION_WEIGHT / 100.0,
            "skip_frames":       MOTION_SKIP,
        }
        motion_detector = MotionDetector(motion_cfg)
        qr_detector     = QRDetector({})

        while not self.stop_event.is_set():
            try:
                frame = self.in_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            annotated  = frame.copy()
            total      = 0
            active     = []
            new_crops  = {}
            fh, fw     = frame.shape[:2]

            def _make_crop(x1, y1, x2, y2, color, label: str = "",
                           pts=None) -> np.ndarray:
                """Crop raw frame, draw box/polygon, then overlay the label on the image."""
                cx1 = max(0, x1 - _CROP_PAD)
                cy1 = max(0, y1 - _CROP_PAD)
                cx2 = min(fw, x2 + _CROP_PAD)
                cy2 = min(fh, y2 + _CROP_PAD)
                c = frame[cy1:cy2, cx1:cx2].copy()
                ox, oy = cx1, cy1
                if pts is not None:
                    local_pts = np.array([(px - ox, py - oy) for px, py in pts],
                                         dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(c, [local_pts], True, color, 2)
                else:
                    cv2.rectangle(c, (x1 - ox, y1 - oy), (x2 - ox, y2 - oy), color, 2)
                # Label bar at bottom of crop image
                if label and c.shape[0] > 20 and c.shape[1] > 10:
                    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                    (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
                    bar_h = th + 8
                    bar_y = max(0, c.shape[0] - bar_h)
                    cv2.rectangle(c, (0, bar_y), (c.shape[1], c.shape[0]), (0, 0, 0), -1)
                    cv2.putText(c, label, (4, bar_y + th + 3),
                                font, scale, color, thick, cv2.LINE_AA)
                return c

            # YOLO inference — select active concentric model on the fly
            conf_thresh     = self.ui_state.get_conf_threshold()
            bw_mode         = self.ui_state.get_show("concentric_bw")
            hazmat_labeled  = self.ui_state.get_show("hazmat_labeled")
            conc_key        = "Concentrics_BW" if bw_mode else "Concentrics_Color"

            run_specs = []
            if self.ui_state.get_show("show_concentrics") and conc_key in self.models:
                run_specs.append(("Concentrics", self.models[conc_key], True))
            if self.ui_state.get_show("show_valves") and "Valves" in self.models:
                run_specs.append(("Valves", self.models["Valves"], True))
            if self.ui_state.get_show("show_hazmat") and "Hazmat" in self.models:
                run_specs.append(("Hazmat", self.models["Hazmat"], hazmat_labeled))

            for display_name, cfg, use_labels in run_specs:
                display_classes = (cfg["classes"] if use_labels
                                   else ["HAZMAT"] * len(cfg["classes"]))
                results   = cfg["model"](frame, conf=conf_thresh,
                                         verbose=False, device=self.device)
                annotated, count = draw_detections(
                    annotated, results, display_classes, cfg["colors"], conf_thresh
                )
                total += count
                if count:
                    active.append(display_name)
                    best   = max(results[0].boxes, key=lambda b: float(b.conf))
                    x1, y1, x2, y2 = map(int, best.xyxy[0])
                    cls_id = int(best.cls)
                    lbl    = display_classes[cls_id]
                    color  = cfg["colors"][cls_id]
                    tag    = f"{lbl}  {float(best.conf)*100:.0f}%"
                    new_crops[display_name] = (_make_crop(x1, y1, x2, y2, color, tag), tag)

            # Motion detection
            motion_detector.update_config(self.ui_state.get_motion_config())
            motion_boxes: list = []
            if self.ui_state.get_show("show_motion"):
                motion_boxes = motion_detector.detect(frame)
                if motion_boxes:
                    annotated = draw_motion_overlays(annotated, motion_boxes)

            # QR detection
            qr_results: list = []
            if self.ui_state.get_show("show_qr"):
                qr_results = qr_detector.detect(frame)
                if qr_results:
                    annotated = draw_qr_overlays(annotated, qr_results)
                    qr   = qr_results[0]
                    x, y, w, h = qr.bbox
                    data = qr.data or "QR"
                    new_crops["QR"] = (
                        _make_crop(x, y, x + w, y + h, (0, 220, 60),
                                   label=data, pts=qr.points),
                        data,
                    )

            active_str = " + ".join(active) if active else ""
            af = AnnotatedFrame(
                image=annotated,
                detection_count=total,
                active_models=active_str,
                motion_count=len(motion_boxes),
                qr_count=len(qr_results),
                new_crops=new_crops,
            )
            try:
                self.out_queue.put_nowait(af)
            except queue.Full:
                pass

        print("[Inference] Hilo terminado.")
