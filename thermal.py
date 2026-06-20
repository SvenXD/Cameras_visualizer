import queue
import socket
import struct
import threading
import time
from dataclasses import dataclass

import numpy as np
import cv2
import serial

from config import (
    THERM_W, THERM_H, PIXELS, DATA_BYTES, HEADER,
    SCALE, PANEL_W, PANEL_H, INTERP_OPTIONS,
)

# ── Wire protocol (must match thermal_stream_server.py) ───────────────────────
_MAGIC             = b"TFRM"
_FRAME_HEADER_FMT  = "<4sIHH"
_FRAME_HEADER_SIZE = struct.calcsize(_FRAME_HEADER_FMT)   # 12
_FRAME_DATA_SIZE   = THERM_W * THERM_H * 4                # float32 per pixel
_FRAME_TOTAL_SIZE  = _FRAME_HEADER_SIZE + _FRAME_DATA_SIZE # 3084


@dataclass
class ThermalFrame:
    fixed:     np.ndarray
    dead_mask: np.ndarray
    t_min:     float
    t_max:     float
    frame_num: int


def fix_dead_pixels(temps: np.ndarray) -> tuple:
    flat    = temps.flatten()
    median  = np.median(flat)
    mad     = np.median(np.abs(flat - median))
    thresh  = max(mad * 4.0, 2.0)

    dead_mask = np.abs(temps - median) > thresh
    fixed     = temps.copy()

    for y, x in zip(*np.where(dead_mask)):
        y0, y1 = max(0, y - 1), min(THERM_H, y + 2)
        x0, x1 = max(0, x - 1), min(THERM_W,  x + 2)
        region = temps[y0:y1, x0:x1]
        valid  = region[~dead_mask[y0:y1, x0:x1]]
        fixed[y, x] = valid.mean() if valid.size > 0 else median

    return fixed, dead_mask


def sync_header(ser: serial.Serial) -> bool:
    idx = 0
    for _ in range(20000):
        b = ser.read(1)
        if not b:
            return False
        if b[0] == HEADER[idx]:
            idx += 1
            if idx == 4:
                return True
        else:
            idx = 1 if b[0] == HEADER[0] else 0
    return False


def detect_hot_bbox(temps: np.ndarray, t_min: float, t_max: float):
    t_range = t_max - t_min
    if t_range < 1.0:
        return None

    threshold = t_min + t_range * 0.80
    hot_mask  = (temps >= threshold).astype(np.uint8) * 255
    kernel    = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    hot_mask  = cv2.dilate(hot_mask, kernel, iterations=1)

    contours, _ = cv2.findContours(hot_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 1:
        return None

    x, y, w, h = cv2.boundingRect(largest)
    t_peak = float(temps[y:y+h, x:x+w].max())
    return x, y, x + w, y + h, t_peak


def render_thermal_panel(frame: ThermalFrame, interp_flag: int,
                          out_w: int = PANEL_W, out_h: int = PANEL_H) -> np.ndarray:
    """Produces an out_w × out_h BGR image from a ThermalFrame."""
    fixed, dead_mask, t_min, t_max = (
        frame.fixed, frame.dead_mask, frame.t_min, frame.t_max
    )

    clipped  = np.clip(fixed, t_min, t_max)
    norm     = ((clipped - t_min) / max(t_max - t_min, 0.1) * 255).astype(np.uint8)
    color_img = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    big       = cv2.resize(color_img, (out_w, out_h), interpolation=interp_flag)

    # Mark dead pixels in blue
    dead_big = cv2.resize(dead_mask.astype(np.uint8) * 255,
                          (out_w, out_h),
                          interpolation=cv2.INTER_NEAREST)
    big[dead_big > 0] = [255, 0, 0]

    # Hot-zone bounding box — scale coords to output size
    sx = out_w / THERM_W
    sy = out_h / THERM_H
    bbox = detect_hot_bbox(fixed, t_min, t_max)
    if bbox:
        x1, y1, x2, y2, t_peak = bbox
        bx1, by1 = int(x1 * sx), int(y1 * sy)
        bx2, by2 = int(x2 * sx), int(y2 * sy)
        cv2.rectangle(big, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
        tag = f"HOT {t_peak:.1f}C"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        tag_y = max(by1 - 6, th + 4)
        cv2.rectangle(big, (bx1, tag_y - th - 4), (bx1 + tw + 6, tag_y + 4),
                      (0, 0, 255), -1)
        cv2.putText(big, tag, (bx1 + 3, tag_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    # Info bar
    interp_name = next(n for n, f in INTERP_OPTIONS if f == interp_flag)
    n_dead = int(dead_mask.sum())
    info = f"{t_min:.1f}-{t_max:.1f}C  {interp_name}"
    if n_dead:
        info += f"  dead:{n_dead}"
    cv2.putText(big, info, (6, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    return big


class SerialReaderThread(threading.Thread):
    def __init__(self, port: str, baud: int,
                 out_queue: queue.Queue,
                 stop_event: threading.Event):
        super().__init__(name="SerialReader", daemon=True)
        self.port       = port
        self.baud       = baud
        self.out_queue  = out_queue
        self.stop_event = stop_event

    def run(self) -> None:
        print(f"[Thermal] Conectando a {self.port} @ {self.baud}...")
        try:
            ser = serial.Serial(self.port, self.baud, timeout=2)
        except serial.SerialException as e:
            print(f"[Thermal] Error al abrir puerto: {e}")
            return

        ser.reset_input_buffer()
        time.sleep(0.3)
        ser.reset_input_buffer()
        print("[Thermal] Buscando header...")

        frame_num = 0
        while not self.stop_event.is_set():
            if not sync_header(ser):
                print("[Thermal] Header no encontrado, reintentando...")
                continue

            raw = b""
            while len(raw) < DATA_BYTES and not self.stop_event.is_set():
                chunk = ser.read(DATA_BYTES - len(raw))
                if not chunk:
                    break
                raw += chunk

            if len(raw) < DATA_BYTES:
                continue

            pixels = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 100.0
            temps  = pixels.reshape(THERM_H, THERM_W)

            fixed, dead_mask = fix_dead_pixels(temps)
            t_min = float(np.percentile(fixed, 2))
            t_max = float(np.percentile(fixed, 98))
            frame_num += 1

            tf = ThermalFrame(fixed, dead_mask, t_min, t_max, frame_num)
            try:
                self.out_queue.put_nowait(tf)
            except queue.Full:
                pass

        ser.close()
        print("[Thermal] Hilo terminado.")


class ThermalStreamClient(threading.Thread):
    """
    Connects to the robot's thermal_stream_server over TCP and converts
    incoming raw temperature frames into ThermalFrame objects for the
    render loop.  Reconnects automatically on connection loss.
    """
    def __init__(self, host: str, port: int,
                 out_queue: queue.Queue,
                 stop_event: threading.Event,
                 reconnect_delay: float = 3.0):
        super().__init__(name="ThermalStream", daemon=True)
        self.host             = host
        self.port             = port
        self.out_queue        = out_queue
        self.stop_event       = stop_event
        self.reconnect_delay  = reconnect_delay

    # ── Internal helpers ──────────────────────────────────────────────────────
    @staticmethod
    def _recv_exact(sock: socket.socket, n: int) -> bytes:
        """Read exactly n bytes; raises ConnectionError on EOF."""
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Server closed connection")
            buf += chunk
        return buf

    def _process_raw(self, raw_temps: np.ndarray, frame_num: int) -> ThermalFrame:
        fixed, dead_mask = fix_dead_pixels(raw_temps)
        t_min = float(np.percentile(fixed, 2))
        t_max = float(np.percentile(fixed, 98))
        return ThermalFrame(fixed, dead_mask, t_min, t_max, frame_num)

    # ── Main loop ─────────────────────────────────────────────────────────────
    def run(self) -> None:
        while not self.stop_event.is_set():
            print(f"[ThermalStream] Conectando a {self.host}:{self.port}...", flush=True)
            try:
                sock = socket.create_connection((self.host, self.port), timeout=5)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError as e:
                print(f"[ThermalStream] Fallo al conectar: {e} — reintentando...", flush=True)
                self.stop_event.wait(self.reconnect_delay)
                continue

            print(f"[ThermalStream] Conectado a {self.host}:{self.port}", flush=True)
            try:
                while not self.stop_event.is_set():
                    # Read fixed-size frame
                    raw = self._recv_exact(sock, _FRAME_TOTAL_SIZE)

                    # Validate magic
                    magic, frame_num, w, h = struct.unpack_from(_FRAME_HEADER_FMT, raw)
                    if magic != _MAGIC or w != THERM_W or h != THERM_H:
                        print("[ThermalStream] Frame invalido, re-sincronizando...", flush=True)
                        continue

                    # Unpack temperature data
                    temps = np.frombuffer(raw[_FRAME_HEADER_SIZE:], dtype="<f4") \
                              .reshape(THERM_H, THERM_W).copy()

                    tf = self._process_raw(temps, frame_num)
                    try:
                        self.out_queue.put_nowait(tf)
                    except queue.Full:
                        pass

            except (ConnectionError, OSError) as e:
                print(f"[ThermalStream] Conexion perdida: {e}", flush=True)
            finally:
                try:
                    sock.close()
                except OSError:
                    pass

            if not self.stop_event.is_set():
                self.stop_event.wait(self.reconnect_delay)

        print("[ThermalStream] Hilo terminado.", flush=True)
