"""Drawing canvas, stroke smoothing, blending, and PNG export engine.

Maintains a separate NumPy canvas for artwork, applies exponential moving
average (EMA) smoothing to finger coordinates, draws continuous lines with
``cv2.line``, blends artwork cleanly onto the webcam frame without touching
the toolbar, and saves paintings as timestamped PNG files in ``output/``.
"""

from datetime import datetime
import math
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

import config
from hand_tracking import Gesture, HandDetectionResult
from toolbar import Toolbar

Point = Tuple[int, int]


class VirtualPainter:
    """Manages the virtual canvas, smooth brush strokes, erasing, and saving."""

    def __init__(
        self,
        width: int = config.FRAME_WIDTH,
        height: int = config.FRAME_HEIGHT,
        smoothing_alpha: float = config.SMOOTHING_ALPHA,
        min_step_px: int = config.MIN_DRAW_STEP_PX,
    ) -> None:
        if not (0.0 < smoothing_alpha <= 1.0):
            raise ValueError("smoothing_alpha must be in (0.0, 1.0]")

        self.width: int = width
        self.height: int = height
        self.smoothing_alpha: float = smoothing_alpha
        self.min_step_px: int = min_step_px

        self.canvas: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)
        self._prev_point: Optional[Point] = None
        self._smoothed_point: Optional[Tuple[float, float]] = None

    def ensure_canvas_size(self, height: int, width: int) -> None:
        """Resize the drawing canvas if the incoming camera resolution changes."""
        if self.canvas.shape[0] == height and self.canvas.shape[1] == width:
            return
        resized = cv2.resize(self.canvas, (width, height), interpolation=cv2.INTER_NEAREST)
        self.canvas = resized
        self.width = width
        self.height = height
        self.reset_stroke()

    def reset_stroke(self) -> None:
        """Break stroke continuity so the next draw gesture starts a fresh line."""
        self._prev_point = None
        self._smoothed_point = None

    def _smooth_point(self, raw_point: Point) -> Point:
        """Apply exponential moving average smoothing to reduce hand jitter."""
        rx, ry = float(raw_point[0]), float(raw_point[1])
        if self._smoothed_point is None:
            self._smoothed_point = (rx, ry)
        else:
            alpha = self.smoothing_alpha
            sx = alpha * rx + (1.0 - alpha) * self._smoothed_point[0]
            sy = alpha * ry + (1.0 - alpha) * self._smoothed_point[1]
            self._smoothed_point = (sx, sy)

        # Keep coordinates inside the drawable area below the toolbar.
        min_y = min(config.TOOLBAR_HEIGHT + 1, self.height - 1)
        px = min(max(int(round(self._smoothed_point[0])), 0), self.width - 1)
        py = min(max(int(round(self._smoothed_point[1])), min_y), self.height - 1)
        return (px, py)

    def draw_point(
        self,
        raw_point: Point,
        color: config.BGRColor,
        thickness: int,
    ) -> Point:
        """Draw a smooth continuous stroke toward raw_point on the canvas."""
        smoothed = self._smooth_point(raw_point)

        if self._prev_point is None:
            cv2.circle(
                self.canvas,
                smoothed,
                max(1, thickness // 2),
                color,
                -1,
                cv2.LINE_8,
            )
            self._prev_point = smoothed
            return smoothed

        distance = math.hypot(
            smoothed[0] - self._prev_point[0],
            smoothed[1] - self._prev_point[1],
        )
        if distance >= self.min_step_px:
            cv2.line(
                self.canvas,
                self._prev_point,
                smoothed,
                color,
                thickness,
                cv2.LINE_8,
            )
            self._prev_point = smoothed

        return smoothed

    def update_from_hand(
        self,
        detection: HandDetectionResult,
        toolbar: Toolbar,
    ) -> Optional[Point]:
        """Update canvas strokes based on the stabilized hand gesture and toolbar."""
        if (
            not detection.detected
            or detection.gesture != Gesture.DRAW
            or detection.index_tip is None
        ):
            self.reset_stroke()
            return None

        ix, iy = detection.index_tip
        if iy <= config.TOOLBAR_HEIGHT:
            self.reset_stroke()
            return None

        return self.draw_point(
            (ix, iy),
            color=toolbar.active_draw_color,
            thickness=toolbar.brush_thickness,
        )

    def clear(self) -> None:
        """Erase the entire drawing canvas and reset stroke state."""
        self.canvas.fill(0)
        self.reset_stroke()

    def blend_with_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Overlay canvas strokes onto frame_bgr while leaving the toolbar intact."""
        if frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr

        frame_h, frame_w = frame_bgr.shape[:2]
        self.ensure_canvas_size(frame_h, frame_w)

        top = min(config.TOOLBAR_HEIGHT, frame_h)
        if top >= frame_h:
            return frame_bgr

        canvas_roi = self.canvas[top:, :]
        frame_roi = frame_bgr[top:, :]

        # Pure black (0, 0, 0) pixels on the canvas act as transparent background.
        paint_mask = np.any(canvas_roi > 0, axis=2)
        frame_roi[paint_mask] = canvas_roi[paint_mask]
        return frame_bgr

    def draw_cursor(
        self,
        frame_bgr: np.ndarray,
        detection: HandDetectionResult,
        toolbar: Toolbar,
    ) -> np.ndarray:
        """Draw a visual cursor ring on the fingertip for Draw or Select feedback."""
        if not detection.detected or detection.index_tip is None:
            return frame_bgr

        ix, iy = detection.index_tip
        if detection.gesture == Gesture.DRAW and iy > config.TOOLBAR_HEIGHT:
            radius = max(4, toolbar.brush_thickness // 2)
            ring_color = (
                (230, 230, 235)
                if toolbar.active_tool == "ERASER"
                else toolbar.selected_color_bgr
            )
            cv2.circle(frame_bgr, (ix, iy), radius, ring_color, 2, cv2.LINE_AA)
            cv2.circle(
                frame_bgr,
                (ix, iy),
                radius + 2,
                config.DRAW_CURSOR_RING_COLOR,
                1,
                cv2.LINE_AA,
            )
        elif detection.gesture == Gesture.SELECT:
            cv2.circle(
                frame_bgr, (ix, iy), 10, config.SELECT_CURSOR_COLOR, 2, cv2.LINE_AA
            )
            if detection.middle_tip is not None:
                mx, my = detection.middle_tip
                cv2.circle(
                    frame_bgr,
                    (mx, my),
                    8,
                    config.SELECT_CURSOR_COLOR,
                    2,
                    cv2.LINE_AA,
                )

        return frame_bgr

    def save(self, output_dir: Optional[Path] = None) -> Path:
        """Save the artwork below the toolbar as a timestamped transparent PNG."""
        target_dir = Path(output_dir or config.OUTPUT_DIR)
        target_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = target_dir / f"painting_{timestamp}.png"
        counter = 1
        while filepath.exists():
            filepath = target_dir / f"painting_{timestamp}_{counter:02d}.png"
            counter += 1

        top = min(config.TOOLBAR_HEIGHT, self.height)
        artwork = self.canvas[top:, :] if top < self.height else self.canvas

        # Export as 4-channel BGRA so every paint color (including White & Charcoal)
        # remains visible on a clean transparent background.
        alpha = np.where(np.any(artwork > 0, axis=2), 255, 0).astype(np.uint8)
        bgra = np.dstack((artwork, alpha))

        success = cv2.imwrite(str(filepath), bgra)
        if not success:
            raise IOError(f"Failed to write PNG image to '{filepath}'")

        return filepath
