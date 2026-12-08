"""Central configuration for the AI Virtual Painter application.

Keeping paths, camera settings, colors, brush options, UI theme values,
and gesture thresholds in one file makes the app easy to customize without
editing the core computer vision or drawing logic.
"""

from pathlib import Path
from typing import Dict, List, Tuple

# Type alias for an OpenCV color tuple in (Blue, Green, Red) order.
BGRColor = Tuple[int, int, int]

# ---------------------------------------------------------------------------
# 1. Project Paths & Model Asset
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
ASSETS_DIR: Path = BASE_DIR / "assets"
OUTPUT_DIR: Path = BASE_DIR / "output"

MODEL_FILENAME: str = "hand_landmarker.task"
MODEL_PATH: Path = ASSETS_DIR / MODEL_FILENAME
MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# ---------------------------------------------------------------------------
# 2. Webcam & Window Settings
# ---------------------------------------------------------------------------
CAMERA_INDEX: int = 0
FRAME_WIDTH: int = 1280
FRAME_HEIGHT: int = 720
FLIP_FRAME: bool = True  # Mirror image so hand motion feels natural
WINDOW_NAME: str = "AI Virtual Painter"

# ---------------------------------------------------------------------------
# 3. Toolbar Layout & Dark UI Theme (Colors in OpenCV BGR format)
# ---------------------------------------------------------------------------
TOOLBAR_HEIGHT: int = 112
TOOLBAR_BG_COLOR: BGRColor = (24, 24, 30)
TOOLBAR_BORDER_COLOR: BGRColor = (60, 62, 74)
STATUS_BAR_BG_COLOR: BGRColor = (34, 36, 46)

BUTTON_BG_COLOR: BGRColor = (48, 50, 62)
BUTTON_ACTIVE_BG_COLOR: BGRColor = (85, 115, 220)
BUTTON_HOVER_BG_COLOR: BGRColor = (70, 74, 92)
BUTTON_DANGER_COLOR: BGRColor = (60, 60, 195)
BUTTON_SUCCESS_COLOR: BGRColor = (75, 165, 65)

TEXT_PRIMARY_COLOR: BGRColor = (245, 245, 250)
TEXT_MUTED_COLOR: BGRColor = (175, 180, 195)
ACTIVE_RING_COLOR: BGRColor = (255, 255, 255)

# ---------------------------------------------------------------------------
# 4. 12-Color Palette (BGR Order: Blue, Green, Red)
# Note: Charcoal uses (45, 45, 50) instead of pure (0, 0, 0) because pure black
# is used as the transparent background on the drawing canvas.
# ---------------------------------------------------------------------------
COLOR_PALETTE: List[Tuple[str, BGRColor]] = [
    ("Crimson", (60, 40, 235)),
    ("Orange", (30, 130, 255)),
    ("Gold", (40, 215, 255)),
    ("Lime", (70, 220, 80)),
    ("Emerald", (130, 190, 40)),
    ("Cyan", (240, 210, 40)),
    ("Sky Blue", (255, 150, 50)),
    ("Royal Blue", (220, 75, 45)),
    ("Violet", (235, 70, 155)),
    ("Magenta", (180, 50, 230)),
    ("White", (255, 255, 255)),
    ("Charcoal", (45, 45, 50)),
]
DEFAULT_COLOR_INDEX: int = 0

# ---------------------------------------------------------------------------
# 5. Brush, Eraser & Stroke Smoothing Settings
# ---------------------------------------------------------------------------
BRUSH_SIZES: Dict[str, int] = {
    "S": 6,
    "M": 14,
    "L": 26,
}
DEFAULT_BRUSH_SIZE_KEY: str = "M"
ERASER_THICKNESS: int = 48

# Exponential moving average factor (0.0 = heavy lag/smoothing, 1.0 = raw input)
SMOOTHING_ALPHA: float = 0.45
MIN_DRAW_STEP_PX: int = 2

# ---------------------------------------------------------------------------
# 6. MediaPipe Hand Tracking & Gesture Stability Settings
# ---------------------------------------------------------------------------
MAX_NUM_HANDS: int = 1
MIN_HAND_DETECTION_CONFIDENCE: float = 0.6
MIN_HAND_PRESENCE_CONFIDENCE: float = 0.6
MIN_TRACKING_CONFIDENCE: float = 0.6

# Require a gesture to stay consistent for N consecutive frames before acting
GESTURE_STABILITY_FRAMES: int = 3

# Cooldown between toolbar button triggers to prevent accidental double-clicks
SELECTION_COOLDOWN_SEC: float = 0.65
SAVE_BANNER_DURATION_SEC: float = 1.5

# Hand visualization colors (BGR)
LANDMARK_POINT_COLOR: BGRColor = (0, 230, 180)
LANDMARK_LINE_COLOR: BGRColor = (220, 220, 230)
DRAW_CURSOR_RING_COLOR: BGRColor = (255, 255, 255)
SELECT_CURSOR_COLOR: BGRColor = (0, 215, 255)


def ensure_directories() -> None:
    """Create required asset and output directories if they do not exist."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def validate_config() -> None:
    """Run basic sanity checks on configuration values."""
    if len(COLOR_PALETTE) != 12:
        raise ValueError(f"Expected 12 colors in COLOR_PALETTE, got {len(COLOR_PALETTE)}")
    if not (0 <= DEFAULT_COLOR_INDEX < len(COLOR_PALETTE)):
        raise ValueError("DEFAULT_COLOR_INDEX is out of range")
    if DEFAULT_BRUSH_SIZE_KEY not in BRUSH_SIZES:
        raise ValueError("DEFAULT_BRUSH_SIZE_KEY must exist in BRUSH_SIZES")
    if TOOLBAR_HEIGHT >= FRAME_HEIGHT:
        raise ValueError("TOOLBAR_HEIGHT must be smaller than FRAME_HEIGHT")
    for name, bgr in COLOR_PALETTE:
        if bgr == (0, 0, 0):
            raise ValueError(f"Color '{name}' cannot be pure black (0, 0, 0)")
