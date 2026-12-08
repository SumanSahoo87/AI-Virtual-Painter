"""Main application entry point for the AI Virtual Painter.

Connects config, hand_tracking, toolbar, and painter into a real-time webcam
loop with error handling, FPS/gesture overlays, keyboard shortcuts, and clean
resource cleanup.
"""

import sys
import time
from typing import Optional

import cv2
import numpy as np

import config
from hand_tracking import Gesture, HandDetectionResult, HandTracker
from painter import VirtualPainter
from toolbar import Toolbar

MAX_CONSECUTIVE_FRAME_ERRORS = 10


def open_webcam(camera_index: int = config.CAMERA_INDEX) -> cv2.VideoCapture:
    """Open the webcam safely, trying default backend then DirectShow on Windows."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    return cap


def draw_hud_overlay(
    frame_bgr: np.ndarray,
    detection: HandDetectionResult,
    fps: float,
) -> np.ndarray:
    """Draw a compact bottom HUD showing live FPS, gesture state, and hotkeys."""
    frame_h, frame_w = frame_bgr.shape[:2]
    bar_h = 34
    y1 = max(0, frame_h - bar_h)

    cv2.rectangle(frame_bgr, (0, y1), (frame_w, frame_h), config.TOOLBAR_BG_COLOR, -1)
    cv2.line(frame_bgr, (0, y1), (frame_w, y1), config.TOOLBAR_BORDER_COLOR, 1)

    gesture_colors = {
        Gesture.DRAW: (90, 225, 110),
        Gesture.SELECT: (0, 215, 255),
        Gesture.IDLE: config.TEXT_MUTED_COLOR,
    }
    gesture_label = detection.gesture.value if detection.detected else "NO HAND"
    gesture_color = (
        gesture_colors[detection.gesture]
        if detection.detected
        else (120, 130, 220)
    )

    left_text = f"FPS: {fps:4.1f}   |   Gesture: {gesture_label}"
    cv2.putText(
        frame_bgr,
        left_text,
        (16, frame_h - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        gesture_color,
        1,
        cv2.LINE_AA,
    )

    hotkey_text = "Keys: [C] Clear   [S] Save PNG   [Q / ESC] Quit"
    hotkey_size, _ = cv2.getTextSize(hotkey_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    hx = max(16, frame_w - hotkey_size[0] - 16)
    cv2.putText(
        frame_bgr,
        hotkey_text,
        (hx, frame_h - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        config.TEXT_MUTED_COLOR,
        1,
        cv2.LINE_AA,
    )
    return frame_bgr


def save_painting_safely(painter: VirtualPainter, toolbar: Toolbar) -> Optional[str]:
    """Save the current painting to output/ and show feedback on the toolbar."""
    try:
        saved_path = painter.save()
        toolbar.set_feedback(f"Saved: {saved_path.name}")
        print(f"Painting saved to: {saved_path}")
        return str(saved_path)
    except OSError as exc:
        toolbar.set_feedback("Save failed!")
        print(f"ERROR: Could not save painting: {exc}", file=sys.stderr)
        return None


def process_single_frame(
    frame_bgr: np.ndarray,
    tracker: HandTracker,
    toolbar: Toolbar,
    painter: VirtualPainter,
    fps: float = 0.0,
) -> np.ndarray:
    """Run one complete Virtual Painter frame pipeline and return rendered frame."""
    if config.FLIP_FRAME:
        frame_bgr = cv2.flip(frame_bgr, 1)

    detection = tracker.process_frame(frame_bgr)

    if detection.gesture == Gesture.SELECT:
        painter.reset_stroke()
        action = toolbar.handle_selection(detection.index_tip, frame_bgr.shape[1])
        if action.triggered and action.kind == "clear":
            painter.clear()
        elif action.triggered and action.kind == "save":
            save_painting_safely(painter, toolbar)
    else:
        toolbar.clear_hover()
        painter.update_from_hand(detection, toolbar)

    painter.blend_with_frame(frame_bgr)

    if detection.detected:
        tracker.draw_landmarks(frame_bgr, detection.landmarks)

    toolbar.draw(frame_bgr)
    painter.draw_cursor(frame_bgr, detection, toolbar)
    draw_hud_overlay(frame_bgr, detection, fps)

    return frame_bgr


def run_app(
    camera_index: int = config.CAMERA_INDEX,
    model_path: Optional[str] = None,
) -> int:
    """Initialize all components and run the live AI Virtual Painter loop."""
    try:
        config.ensure_directories()
        config.validate_config()
    except (OSError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    try:
        tracker = HandTracker(model_path=model_path)
    except FileNotFoundError as exc:
        print(f"Model error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Failed to initialize MediaPipe HandTracker: {exc}", file=sys.stderr)
        return 1

    cap: Optional[cv2.VideoCapture] = None
    try:
        cap = open_webcam(camera_index)
        if not cap.isOpened():
            print(
                f"Webcam error: Unable to open camera at index {camera_index}.\n"
                "Please verify that your webcam is connected, not in use by another app,\n"
                "and allowed in Windows Privacy & Security -> Camera settings.",
                file=sys.stderr,
            )
            return 1

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or config.FRAME_WIDTH
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or config.FRAME_HEIGHT

        toolbar = Toolbar()
        painter = VirtualPainter(width=actual_w, height=actual_h)

        prev_time = time.perf_counter()
        fps = 0.0
        consecutive_failures = 0

        print("AI Virtual Painter started. Press 'Q' or 'ESC' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_FRAME_ERRORS:
                    print(
                        "Webcam error: Camera disconnected or stopped sending frames.",
                        file=sys.stderr,
                    )
                    return 1
                continue

            consecutive_failures = 0

            now = time.perf_counter()
            dt = now - prev_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            prev_time = now

            output_frame = process_single_frame(frame, tracker, toolbar, painter, fps=fps)
            cv2.imshow(config.WINDOW_NAME, output_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("c"), ord("C")):
                painter.clear()
                toolbar.set_feedback("Canvas cleared!")
            elif key in (ord("s"), ord("S")):
                save_painting_safely(painter, toolbar)

            if cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

        return 0
    except KeyboardInterrupt:
        print("\nInterrupted by user. Cleaning up...")
        return 0
    finally:
        if cap is not None:
            cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(run_app())
