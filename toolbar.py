"""Top toolbar UI, button hit-testing, and tool/color state management.

Draws a dark modern header containing 12 color swatches, Brush/Eraser tools,
brush size selectors (S/M/L), Clear/Save action buttons, and a live status bar
displaying the currently selected color and tool.
"""

from dataclasses import dataclass
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config

Point = Tuple[int, int]
Rect = Tuple[int, int, int, int]


@dataclass(frozen=True)
class ToolbarButton:
    """Represents a clickable/selectable button region inside the toolbar."""

    kind: str  # "color", "tool", "size", or "action"
    value: str
    label: str
    rect: Rect
    color: Optional[config.BGRColor] = None
    color_index: Optional[int] = None

    def contains(self, x: int, y: int) -> bool:
        """Return True if pixel coordinate (x, y) falls inside this button."""
        x1, y1, x2, y2 = self.rect
        return x1 <= x <= x2 and y1 <= y <= y2


@dataclass
class ToolbarAction:
    """Result returned when a finger in SELECT mode interacts with the toolbar."""

    triggered: bool = False
    kind: Optional[str] = None
    value: Optional[str] = None
    message: str = ""


class Toolbar:
    """Manages toolbar layout, selection state, cooldowns, and OpenCV rendering."""

    def __init__(self, cooldown_sec: float = config.SELECTION_COOLDOWN_SEC) -> None:
        self.cooldown_sec: float = cooldown_sec
        self.selected_color_index: int = config.DEFAULT_COLOR_INDEX
        self.active_tool: str = "BRUSH"
        self.brush_size_key: str = config.DEFAULT_BRUSH_SIZE_KEY

        self.hovered_button: Optional[ToolbarButton] = None
        self._last_trigger_time: float = 0.0
        self._cached_width: Optional[int] = None
        self._buttons: List[ToolbarButton] = []

        self._feedback_message: str = ""
        self._feedback_until: float = 0.0

    @property
    def selected_color_name(self) -> str:
        """Return the human-readable name of the currently selected color."""
        return config.COLOR_PALETTE[self.selected_color_index][0]

    @property
    def selected_color_bgr(self) -> config.BGRColor:
        """Return the OpenCV BGR tuple of the currently selected color."""
        return config.COLOR_PALETTE[self.selected_color_index][1]

    @property
    def brush_thickness(self) -> int:
        """Return active stroke thickness in pixels for the current tool."""
        if self.active_tool == "ERASER":
            return config.ERASER_THICKNESS
        return config.BRUSH_SIZES[self.brush_size_key]

    @property
    def active_draw_color(self) -> config.BGRColor:
        """Return the color written to the canvas (black erases on the canvas)."""
        if self.active_tool == "ERASER":
            return (0, 0, 0)
        return self.selected_color_bgr

    def set_feedback(
        self,
        message: str,
        duration_sec: float = config.SAVE_BANNER_DURATION_SEC,
        now: Optional[float] = None,
    ) -> None:
        """Show a temporary confirmation message in the toolbar status strip."""
        current_time = time.monotonic() if now is None else now
        self._feedback_message = message
        self._feedback_until = current_time + duration_sec

    def _get_buttons(self, frame_width: int) -> List[ToolbarButton]:
        """Return cached button layout for frame_width, rebuilding if width changes."""
        if self._cached_width == frame_width and self._buttons:
            return self._buttons

        scale = frame_width / float(config.FRAME_WIDTH)
        margin_x = max(8, int(16 * scale))
        top_y = 14
        btn_h = 46

        buttons: List[ToolbarButton] = []
        cursor_x = margin_x

        # 1. 12 Color Swatches
        swatch_w = max(22, int(44 * scale))
        swatch_gap = max(4, int(8 * scale))
        for idx, (name, bgr) in enumerate(config.COLOR_PALETTE):
            rect = (cursor_x, top_y, cursor_x + swatch_w, top_y + btn_h)
            buttons.append(
                ToolbarButton(
                    kind="color",
                    value=name,
                    label="",
                    rect=rect,
                    color=bgr,
                    color_index=idx,
                )
            )
            cursor_x += swatch_w + swatch_gap

        cursor_x += max(6, int(12 * scale))

        # 2. Brush & Eraser tool buttons
        tool_w = max(56, int(88 * scale))
        btn_gap = max(4, int(8 * scale))
        for tool_name in ("BRUSH", "ERASER"):
            rect = (cursor_x, top_y, cursor_x + tool_w, top_y + btn_h)
            buttons.append(
                ToolbarButton(
                    kind="tool",
                    value=tool_name,
                    label=tool_name,
                    rect=rect,
                )
            )
            cursor_x += tool_w + btn_gap

        cursor_x += max(4, int(6 * scale))

        # 3. Brush size buttons (S, M, L)
        size_w = max(26, int(42 * scale))
        size_gap = max(3, int(6 * scale))
        for size_key in config.BRUSH_SIZES:
            rect = (cursor_x, top_y, cursor_x + size_w, top_y + btn_h)
            buttons.append(
                ToolbarButton(
                    kind="size",
                    value=size_key,
                    label=size_key,
                    rect=rect,
                )
            )
            cursor_x += size_w + size_gap

        cursor_x += max(4, int(8 * scale))

        # 4. Action buttons (Clear & Save)
        action_w = max(62, int(112 * scale))
        for action_name in ("CLEAR", "SAVE"):
            x2 = min(frame_width - margin_x, cursor_x + action_w)
            rect = (cursor_x, top_y, x2, top_y + btn_h)
            buttons.append(
                ToolbarButton(
                    kind="action",
                    value=action_name,
                    label=action_name,
                    rect=rect,
                )
            )
            cursor_x += action_w + btn_gap

        self._cached_width = frame_width
        self._buttons = buttons
        return self._buttons

    def hit_test(self, point: Optional[Point], frame_width: int) -> Optional[ToolbarButton]:
        """Return the button under point (x, y), or None if no button is hit."""
        if point is None:
            return None
        x, y = point
        if y > config.TOOLBAR_HEIGHT:
            return None
        for button in self._get_buttons(frame_width):
            if button.contains(x, y):
                return button
        return None

    def clear_hover(self) -> None:
        """Reset hover highlight when leaving SELECT mode."""
        self.hovered_button = None

    def handle_selection(
        self,
        point: Optional[Point],
        frame_width: int,
        now: Optional[float] = None,
    ) -> ToolbarAction:
        """Process a finger coordinate in SELECT mode and apply any button click."""
        current_time = time.monotonic() if now is None else now
        button = self.hit_test(point, frame_width)
        self.hovered_button = button

        if button is None:
            return ToolbarAction()

        # Respect cooldown so holding a finger on Clear/Save doesn't spam actions.
        if (current_time - self._last_trigger_time) < self.cooldown_sec:
            return ToolbarAction()

        if button.kind == "color" and button.color_index is not None:
            if (
                self.selected_color_index == button.color_index
                and self.active_tool == "BRUSH"
            ):
                return ToolbarAction()
            self.selected_color_index = button.color_index
            self.active_tool = "BRUSH"
            self._last_trigger_time = current_time
            msg = f"Selected {button.value}"
            self.set_feedback(msg, now=current_time)
            return ToolbarAction(True, "color", button.value, msg)

        if button.kind == "tool":
            if self.active_tool == button.value:
                return ToolbarAction()
            self.active_tool = button.value
            self._last_trigger_time = current_time
            msg = f"Switched to {button.value}"
            self.set_feedback(msg, now=current_time)
            return ToolbarAction(True, "tool", button.value, msg)

        if button.kind == "size":
            if self.brush_size_key == button.value and self.active_tool == "BRUSH":
                return ToolbarAction()
            self.brush_size_key = button.value
            self.active_tool = "BRUSH"
            self._last_trigger_time = current_time
            msg = f"Brush size {button.value} ({self.brush_thickness}px)"
            self.set_feedback(msg, now=current_time)
            return ToolbarAction(True, "size", button.value, msg)

        if button.kind == "action":
            self._last_trigger_time = current_time
            action_key = button.value.lower()
            msg = "Canvas cleared!" if action_key == "clear" else "Saving painting..."
            self.set_feedback(msg, now=current_time)
            return ToolbarAction(True, action_key, button.value, msg)

        return ToolbarAction()

    def _is_active_button(self, button: ToolbarButton) -> bool:
        """Return True if button represents the currently active color/tool/size."""
        if button.kind == "color":
            return (
                self.active_tool == "BRUSH"
                and button.color_index == self.selected_color_index
            )
        if button.kind == "tool":
            return self.active_tool == button.value
        if button.kind == "size":
            return self.brush_size_key == button.value and self.active_tool == "BRUSH"
        return False

    def _button_fill_color(self, button: ToolbarButton, hovered: bool) -> config.BGRColor:
        """Choose the background BGR color for non-swatch buttons."""
        if button.kind == "action":
            if button.value == "CLEAR":
                return (80, 80, 220) if hovered else config.BUTTON_DANGER_COLOR
            if button.value == "SAVE":
                return (95, 190, 85) if hovered else config.BUTTON_SUCCESS_COLOR
        if self._is_active_button(button):
            return config.BUTTON_ACTIVE_BG_COLOR
        if hovered:
            return config.BUTTON_HOVER_BG_COLOR
        return config.BUTTON_BG_COLOR

    def draw(self, frame_bgr: np.ndarray, now: Optional[float] = None) -> np.ndarray:
        """Render the complete dark toolbar, buttons, and status bar onto frame_bgr."""
        if frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr

        current_time = time.monotonic() if now is None else now
        frame_h, frame_w = frame_bgr.shape[:2]
        bar_h = min(config.TOOLBAR_HEIGHT, frame_h)

        # Main dark toolbar background & bottom separator line
        cv2.rectangle(frame_bgr, (0, 0), (frame_w, bar_h), config.TOOLBAR_BG_COLOR, -1)
        cv2.line(frame_bgr, (0, bar_h), (frame_w, bar_h), config.TOOLBAR_BORDER_COLOR, 2)

        # Draw all interactive buttons
        for button in self._get_buttons(frame_w):
            x1, y1, x2, y2 = button.rect
            is_hovered = self.hovered_button == button
            is_active = self._is_active_button(button)

            if button.kind == "color" and button.color is not None:
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), button.color, -1)
                border_color = (
                    config.ACTIVE_RING_COLOR
                    if (is_active or is_hovered)
                    else config.TOOLBAR_BORDER_COLOR
                )
                thickness = 3 if is_active else (2 if is_hovered else 1)
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), border_color, thickness)
                if is_active:
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    dot_color = (30, 30, 35) if sum(button.color) > 450 else (255, 255, 255)
                    cv2.circle(frame_bgr, (cx, cy), 5, dot_color, -1, cv2.LINE_AA)
            else:
                fill_color = self._button_fill_color(button, is_hovered)
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), fill_color, -1)
                border_color = (
                    config.ACTIVE_RING_COLOR
                    if (is_active or is_hovered)
                    else config.TOOLBAR_BORDER_COLOR
                )
                thickness = 2 if (is_active or is_hovered) else 1
                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), border_color, thickness)

                text_size, _ = cv2.getTextSize(
                    button.label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2
                )
                tx = x1 + (x2 - x1 - text_size[0]) // 2
                ty = y1 + (y2 - y1 + text_size[1]) // 2
                cv2.putText(
                    frame_bgr,
                    button.label,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    config.TEXT_PRIMARY_COLOR,
                    2,
                    cv2.LINE_AA,
                )

        # Bottom status strip inside the toolbar
        status_y1 = 72
        status_y2 = bar_h - 4
        if status_y2 > status_y1:
            cv2.rectangle(
                frame_bgr,
                (0, status_y1),
                (frame_w, status_y2),
                config.STATUS_BAR_BG_COLOR,
                -1,
            )

            # Selected color swatch indicator
            swatch_x1, swatch_y1 = 16, status_y1 + 6
            swatch_x2, swatch_y2 = swatch_x1 + 22, status_y2 - 6
            cv2.rectangle(
                frame_bgr,
                (swatch_x1, swatch_y1),
                (swatch_x2, swatch_y2),
                self.selected_color_bgr,
                -1,
            )
            cv2.rectangle(
                frame_bgr,
                (swatch_x1, swatch_y1),
                (swatch_x2, swatch_y2),
                config.ACTIVE_RING_COLOR,
                1,
            )

            status_text = (
                f"Color: {self.selected_color_name}   |   "
                f"Tool: {self.active_tool}   |   "
                f"Size: {self.brush_thickness}px"
            )
            cv2.putText(
                frame_bgr,
                status_text,
                (48, status_y2 - 11),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                config.TEXT_PRIMARY_COLOR,
                1,
                cv2.LINE_AA,
            )

            # Right-aligned feedback banner or gesture cheat-sheet
            if current_time < self._feedback_until and self._feedback_message:
                right_text = self._feedback_message
                right_color = (120, 235, 140)
            else:
                right_text = "1 Finger: Draw  |  2 Fingers: Select  |  Fist/Palm: Pause"
                right_color = config.TEXT_MUTED_COLOR

            right_size, _ = cv2.getTextSize(
                right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            rx = max(16, frame_w - right_size[0] - 18)
            cv2.putText(
                frame_bgr,
                right_text,
                (rx, status_y2 - 11),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                right_color,
                1,
                cv2.LINE_AA,
            )

        return frame_bgr
