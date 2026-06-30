#!/usr/bin/env python3
import os
# Suppress OpenCV bundled-Qt font-directory warnings (cosmetic, no impact on display)
os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.fonts=false")
os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts")
os.environ["GST_DEBUG"] = "3"
"""
main.py — Unified thermal + symbol/valve/motion/QR detection interface.

Receives the robot's camera stream (GStreamer RTP/UDP MJPEG) and thermal
stream (TCP raw float32 frames) and presents them side-by-side with
interactive toggles for interpolation and detection models.

The window is freely resizable; both video panels scale with it.

Usage:
    python main.py [--robot-ip 192.168.123.18] [--camera-port 5000] [--thermal-port 5001]
"""

import argparse
import queue
import threading
import time

import numpy as np
import cv2

from config import (
    PANEL_W, PANEL_H, BTN_H, CANVAS_W, CANVAS_H,
    WIN_NAME, INTERP_OPTIONS, SETTINGS_H, CROPS_H, CROP_TTL,
    ROBOT_IP, CAMERA_PORT, THERMAL_PORT,
)
from ui import UIState, draw_button_bar, draw_settings_panel, mouse_callback
from thermal import ThermalStreamClient, render_thermal_panel, ThermalFrame
from detector import (
    CameraStreamThread, InferenceThread,
    load_models, get_device, render_camera_panel, render_crops_panel, AnnotatedFrame,
)

_MIN_PANEL_W = 160
_MIN_PANEL_H = 90

class FastNavThread(threading.Thread):
    def __init__(self, port: int, out_queue: queue.Queue, stop_event: threading.Event):
        super().__init__(name=f"FastNav-{port}", daemon=True)
        self.port = port
        self.out_queue = out_queue
        self.stop_event = stop_event

    def run(self):
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        from gi.repository import Gst, GstApp
        Gst.init(None)

        # Natively optimized pipeline matching detector.py but stripped down for zero-buffer speed
# Natively optimized pipeline matching H.264 sender
        pipeline_str = (
            f"udpsrc port={self.port} buffer-size=1048576 "
            "! application/x-rtp, media=video, clock-rate=90000, encoding-name=H264, payload=96 "
            "! rtph264depay "
            "! queue leaky=downstream max-size-buffers=1 " 
            "! h264parse ! avdec_h264 ! videoconvert "
            "! video/x-raw,format=BGR "
            "! appsink name=sink emit-signals=false sync=false "
            "max-buffers=1 drop=true"
        )

        print(f"\n[FastNav-{self.port}] INITIALIZING NATIVE GSTREAMER...", flush=True)
        
        def _start_pipeline():
            pl = Gst.parse_launch(pipeline_str)
            pl.set_state(Gst.State.PLAYING)
            return pl, pl.get_by_name("sink"), pl.get_bus()

        try:
            pipeline, sink, bus = _start_pipeline()
            print(f"[FastNav-{self.port}] ✅ Pipeline PLAYING! Listening for UDP packets on port {self.port}...", flush=True)
            frames_received = 0

            while not self.stop_event.is_set():
                # Check the GStreamer bus for fatal stream errors
                msg = bus.poll(Gst.MessageType.ERROR | Gst.MessageType.EOS, 0)
                if msg is not None:
                    if msg.type == Gst.MessageType.ERROR:
                        err, dbg = msg.parse_error()
                        print(f"[FastNav-{self.port}] ❌ GStreamer Engine Error: {err} — {dbg}", flush=True)
                    break

                # Pull sample from the appsink (50ms timeout to keep loop alive)
                sample = sink.emit("try-pull-sample", 50_000_000)
                if sample is None:
                    continue

                if frames_received == 0:
                    print(f"[FastNav-{self.port}] 🟢 SUCCESS: Received the first frame natively!", flush=True)
                elif frames_received % 150 == 0:
                    print(f"[FastNav-{self.port}] Streaming active... (Received {frames_received} frames)", flush=True)
                frames_received += 1

                # Extract frame array buffer and shape dimensions
                buf = sample.get_buffer()
                caps = sample.get_caps().get_structure(0)
                w = caps.get_value("width")
                h = caps.get_value("height")

                ok, info = buf.map(Gst.MapFlags.READ)
                if ok:
                    frame = np.frombuffer(info.data, dtype=np.uint8).reshape((h, w, 3)).copy()
                    buf.unmap(info)

                    # Clear the queue completely to force zero-latency frame dropping
                    while not self.out_queue.empty():
                        try:
                            self.out_queue.get_nowait()
                        except queue.Empty:
                            break
                    try:
                        self.out_queue.put_nowait(frame)
                    except queue.Full:
                        pass
                        
        except Exception as e:
            print(f"[FastNav-{self.port}] ❌ Thread encountered an exception: {e}", flush=True)
        finally:
            try:
                pipeline.set_state(Gst.State.NULL)
                pipeline.get_state(Gst.CLOCK_TIME_NONE)
            except:
                pass
        print(f"[FastNav-{self.port}] Thread safely terminated.", flush=True)

def build_placeholder(label: str, w: int, h: int) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    tx = max((w - tw) // 2, 0)
    ty = max((h + th) // 2, th)
    cv2.putText(img, label, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 80), 1, cv2.LINE_AA)
    return img


def compose_canvas(thermal_panel: np.ndarray,
                   camera_panel: np.ndarray,
                   stream1_panel: np.ndarray,
                   stream2_panel: np.ndarray,
                   state: UIState,
                   last_crops: dict,
                   now: float) -> tuple:
    
    ph, pw = thermal_panel.shape[:2]
    extra  = SETTINGS_H if state.motion_settings_open else 0
    
    # Height is ph * 2 to fit the two rows
    canvas = np.zeros(((ph * 2) + BTN_H + CROPS_H + extra, pw * 2, 3), dtype=np.uint8)

    # ROW 1 (Top)
    canvas[:ph, :pw] = thermal_panel
    canvas[:ph, pw:] = camera_panel
    
    # ROW 2 (Bottom)
    canvas[ph:ph*2, :pw] = stream1_panel
    canvas[ph:ph*2, pw:] = stream2_panel

    rects = draw_button_bar(canvas, state)

    # Crops strip (pushed down by ph * 2)
    crops_y = (ph * 2) + BTN_H
    canvas[crops_y:crops_y + CROPS_H] = render_crops_panel(last_crops, now, pw * 2)

    slider_rects = []
    if state.motion_settings_open:
        slider_rects = draw_settings_panel(canvas, state)

    return canvas, rects, slider_rects


def get_panel_size(win_name: str, settings_open: bool) -> tuple[int, int]:
    """Return current (panel_w, panel_h) from the live window size."""
    extra = SETTINGS_H if settings_open else 0
    try:
        rect  = cv2.getWindowImageRect(win_name)
        win_w = max(rect[2], _MIN_PANEL_W * 2)
        # Ensure we account for the 2x height when shrinking
        win_h = max(rect[3], (_MIN_PANEL_H * 2) + BTN_H + CROPS_H + extra)
    except cv2.error:
        win_w, win_h = CANVAS_W, (CANVAS_H * 2) + CROPS_H + extra
        
    # Divide both width and height by 2 for the 2x2 grid
    return max(win_w // 2, _MIN_PANEL_W), max((win_h - BTN_H - CROPS_H - extra) // 2, _MIN_PANEL_H)


def main():
    parser = argparse.ArgumentParser(description="Cameras manager")
    parser.add_argument("--robot-ip",      default=ROBOT_IP,      help="Robot IP")
    parser.add_argument("--camera-port",   default=CAMERA_PORT,   type=int)
    parser.add_argument("--thermal-port",  default=THERMAL_PORT,  type=int)
    args = parser.parse_args()

    state      = UIState()
    stop_event = threading.Event()

    thermal_q   = queue.Queue(maxsize=1)
    raw_cam_q   = queue.Queue(maxsize=1)
    annotated_q = queue.Queue(maxsize=1)
    
    # STEP 3: Queues for the two new streams
    stream1_q = queue.Queue(maxsize=1)
    stream2_q = queue.Queue(maxsize=1)

    device = get_device()
    models = load_models(device)

    thermal_thread   = ThermalStreamClient(args.robot_ip, args.thermal_port, thermal_q, stop_event)
    cam_thread       = CameraStreamThread(args.camera_port, raw_cam_q, stop_event)
    inference_thread = InferenceThread(models, raw_cam_q, annotated_q, stop_event, state, device)
    
    # STEP 3: Spawn the two new threads on ports 5002 and 5003
    s1_thread = FastNavThread(5004, stream1_q, stop_event)
    s2_thread = FastNavThread(5006, stream2_q, stop_event)

    thermal_thread.start()
    cam_thread.start()
    inference_thread.start()
    s1_thread.start()
    s2_thread.start()

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(WIN_NAME, CANVAS_W, (CANVAS_H * 2) + CROPS_H)
    param = {"rects": [], "slider_rects": [], "state": state}
    cv2.setMouseCallback(WIN_NAME, mouse_callback, param)

    last_tf: ThermalFrame | None   = None
    last_af: AnnotatedFrame | None = None
    
    # STEP 3: Placeholders for the last frames of the new streams
    last_s1: np.ndarray | None = None
    last_s2: np.ndarray | None = None
    
    last_panel_size = (0, 0)

    # {type_name: (crop_bgr, timestamp, label_str)} — persists across frames
    last_crops: dict = {}

    print(
        f"Interfaz activa (redimensionable).\n"
        f"  Camara AI : RTP UDP puerto {args.camera_port}\n"
        f"  Thermal   : TCP {args.robot_ip}:{args.thermal_port}\n"
        f"  Nav Cam 1 : RTP UDP puerto 5002\n"
        f"  Nav Cam 2 : RTP UDP puerto 5003\n"
        f"  CUDA      : {device.upper()}\n"
        f"  Q para salir.",
        flush=True
    )
    while True:
        new_frame = False
        now = time.monotonic()

        # Drain thermal_q to get the absolute latest frame
        while not thermal_q.empty():
            try:
                last_tf = thermal_q.get_nowait()
                new_frame = True
            except queue.Empty:
                break

        # Drain annotated_q to get the absolute latest frame
        while not annotated_q.empty():
            try:
                last_af = annotated_q.get_nowait()
                new_frame = True
                for dtype, (crop, label) in last_af.new_crops.items():
                    last_crops[dtype] = (crop, now, label)
            except queue.Empty:
                break

        # Drain Nav Stream 1
        while not stream1_q.empty():
            try:
                last_s1 = stream1_q.get_nowait()
                new_frame = True
            except queue.Empty:
                break

        # Drain Nav Stream 2
        while not stream2_q.empty():
            try:
                last_s2 = stream2_q.get_nowait()
                new_frame = True
            except queue.Empty:
                break

        # Expire crops older than TTL
        last_crops = {k: v for k, v in last_crops.items() if now - v[1] < CROP_TTL}

        panel_w, panel_h = get_panel_size(WIN_NAME, state.motion_settings_open)
        size_changed = (panel_w, panel_h) != last_panel_size

        if new_frame or size_changed:
            last_panel_size = (panel_w, panel_h)

            if last_tf is not None:
                t_panel = render_thermal_panel(
                    last_tf, INTERP_OPTIONS[state.get_interp()][1],
                    out_w=panel_w, out_h=panel_h
                )
            else:
                t_panel = build_placeholder("Thermal — Conectando...", panel_w, panel_h)

            if last_af is not None:
                c_panel = render_camera_panel(last_af, out_w=panel_w, out_h=panel_h)
            else:
                c_panel = build_placeholder("Camara — Conectando...", panel_w, panel_h)

            # STEP 3: Render the Navigation Streams
            if last_s1 is not None:
                s1_panel = cv2.resize(last_s1, (panel_w, panel_h))
            else:
                s1_panel = build_placeholder("Nav Cam 1 (Port 5002) — Conectando...", panel_w, panel_h)

            if last_s2 is not None:
                s2_panel = cv2.resize(last_s2, (panel_w, panel_h))
            else:
                s2_panel = build_placeholder("Nav Cam 2 (Port 5003) — Conectando...", panel_w, panel_h)

            # Pass all 4 panels to the composer
            canvas, rects, slider_rects = compose_canvas(
                s1_panel, s2_panel, t_panel, c_panel, state, last_crops, now
            )
            
            param["rects"]        = rects
            param["slider_rects"] = slider_rects
            cv2.imshow(WIN_NAME, canvas)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    print("Cerrando...", flush=True)
    stop_event.set()
    thermal_thread.join(timeout=4)
    cam_thread.join(timeout=4)
    inference_thread.join(timeout=4)
    s1_thread.join(timeout=4)
    s2_thread.join(timeout=4)
    cv2.destroyAllWindows()
    print("Listo.", flush=True)


if __name__ == "__main__":
    main()