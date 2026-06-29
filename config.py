from pathlib import Path
import cv2

# ── Network streams (robot → laptop) ─────────────────────────────────────────
ROBOT_IP      = "192.168.0.254"  # Robot IP — override via --robot-ip
CAMERA_PORT   = 5000              # UDP port receiving camera RTP stream
THERMAL_HOST  = "192.168.0.254"  # Same as ROBOT_IP (split for clarity)
THERMAL_PORT  = 5002              # TCP port of thermal stream server

# ── Serial / thermal sensor (local fallback) ──────────────────────────────────
PORT       = "/dev/video2"
BAUD_RATE  = 115200
THERM_W = 96
THERM_H = 96            # Native resolution for HIKMICRO MiniE
PIXELS     = THERM_W * THERM_H
DATA_BYTES = PIXELS * 4         # float32 data uses 4 bytes per pixel
HEADER     = bytes([0x5A, 0x5A, 0x02, 0x06])
SCALE      = 3 

# ── Panel geometry ────────────────────────────────────────────────────────────
PANEL_W  = THERM_W * SCALE   # 384
PANEL_H  = THERM_H * SCALE   # 288
BTN_H    = 38
BTN_MARGIN = 6
CANVAS_W = PANEL_W * 2       # 768
CANVAS_H = PANEL_H + BTN_H   # 336
WIN_NAME = "Laika  |  Thermal + Detection  (Q=salir)"

# ── YOLO models ───────────────────────────────────────────────────────────────
MODEL_DIR         = Path(__file__).parent / "models"
CONCENTRIC_MODEL_COLOR = MODEL_DIR / "concentric_cs_color.pt"
CONCENTRIC_MODEL_BW    = MODEL_DIR / "concentric_cs_black_white.pt"
VALVE_MODEL            = MODEL_DIR / "valves.pt"
HAZMAT_MODEL           = MODEL_DIR / "hazmat.pt"
CONF_THRESHOLD    = 0.50
CONF_DEFAULT_PCT  = 50   # default confidence as integer percent (10–90)

CONCENTRIC_CLASSES = [f"C_{i}" for i in range(1, 11)]
VALVE_CLASSES      = [f"V_{i}" for i in range(1, 11)]
HAZMAT_CLASSES     = [
    "corrosive", "explosives", "flammable_gas", "flammable_solid",
    "fuel_oil", "organic_peroxide", "oxidizer", "poison",
    "radioactive", "spontaneously_combustible",
]

CONCENTRIC_COLORS = [
    (0, 255, 100), (0, 200, 255), (255, 100,   0), (255, 220,   0),
    (180,  0, 255), (0, 255, 200), (255,   0, 140), (100, 255,   0),
    (0, 140, 255), (255, 160,   0),
]
VALVE_COLORS = [
    (0,  80, 255), (255,  40, 180), (40, 200, 255), (255, 255,   0),
    (0, 180,  80), (200,   0, 255), (255, 120,   0), (0, 255, 140),
    (80,  80, 255), (255,  80,  80),
]
HAZMAT_COLORS = [
    (0, 120, 255),  # corrosive          — orange
    (0,   0, 220),  # explosives         — red
    (0, 165, 255),  # flammable_gas      — amber-orange
    (0, 220, 255),  # flammable_solid    — yellow
    (30, 100, 180), # fuel_oil           — dark brown-orange
    (200,  0, 200), # organic_peroxide   — magenta
    (0, 255, 200),  # oxidizer           — yellow-green
    (60, 20, 180),  # poison             — deep purple
    (0, 220, 220),  # radioactive        — yellow
    (0,  60, 255),  # spontaneously_combustible — deep orange
]

# ── Last-detection crops panel ────────────────────────────────────────────────
CROPS_H   = 160   # height of the crops strip below the button bar
CROP_TTL  = 60    # seconds to keep a crop visible after last detection

# ── Motion detection defaults ─────────────────────────────────────────────────
SETTINGS_H        = 180   # height of settings panel (5 rows × 30 px + 30 header)
MOTION_MIN_AREA   = 5000  # px²  (range 100–50000)
MOTION_THRESHOLD  = 25    # 1–100
MOTION_WEIGHT     = 15    # 1–99  (divide by 100 when used)
MOTION_SKIP       = 1     # 1–10

# ── Interpolation options ─────────────────────────────────────────────────────
INTERP_OPTIONS = [
    ("Nearest",  cv2.INTER_NEAREST),
    ("Linear",   cv2.INTER_LINEAR),
    ("Cubic",    cv2.INTER_CUBIC),
    ("Lanczos",  cv2.INTER_LANCZOS4),
]
