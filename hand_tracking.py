"""Real-time hand detection, landmark drawing, and gesture recognition.

Uses the modern MediaPipe Tasks API (``mediapipe.tasks.python.vision.HandLandmarker``)
to detect 21 3D hand keypoints, render the hand skeleton with OpenCV, identify
raised fingers, and output stabilized drawing/selection/idle gestures.
"""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
import time
from typing import Deque, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

import config

Point = Tuple[int, int]

# Landmark indices defined by MediaPipe's 21-point hand model.
THUMB_TIP = 4
THUMB_IP = 3
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20

FINGERTIP_INDICES = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
FINGER_TIP_PIP_PAIRS = (
    (INDEX_TIP, INDEX_PIP),
    (MIDDLE_TIP, MIDDLE_PIP),
    (RING_TIP, RING_PIP),
    (PINKY_TIP, PINKY_PIP),
)


class Gesture(str, Enum):
    """Supported hand gesture states for the Virtual Painter."""

    DRAW = "DRAW"
    SELECT = "SELECT"
    IDLE = "IDLE"


@dataclass
class HandDetectionResult:
    """Structured output produced for each processed video frame."""

    detected: bool = False
    landmarks: List[Point] = field(default_factory=list)
    handedness: str = "Unknown"
    fingers_up: List[int] = field(default_factory=lambda: [0, 0, 0, 0, 0])
    raw_gesture: Gesture = Gesture.IDLE
    gesture: Gesture = Gesture.IDLE
    index_tip: Optional[Point] = None
    middle_tip: Optional[Point] = None


def count_fingers_up(landmarks: Sequence[Point]) -> List[int]:
    """Return a 5-element list [thumb, index, middle, ring, pinky] with 1=up, 0=down.

    Expects 21 (x, y) pixel landmarks ordered according to MediaPipe's hand map.
    """
    if len(landmarks) < 21:
        return [0, 0, 0, 0, 0]

    # Thumb check: compare distance from thumb tip to pinky knuckle against
    # thumb IP joint to pinky knuckle. This works reliably even when mirrored.
    thumb_tip = landmarks[THUMB_TIP]
    thumb_ip = landmarks[THUMB_IP]
    pinky_mcp = landmarks[PINKY_MCP]
    tip_dist = math.hypot(thumb_tip[0] - pinky_mcp[0], thumb_tip[1] - pinky_mcp[1])
    ip_dist = math.hypot(thumb_ip[0] - pinky_mcp[0], thumb_ip[1] - pinky_mcp[1])
    thumb_up = 1 if tip_dist > ip_dist * 1.12 else 0

    fingers = [thumb_up]
    # For the four fingers, smaller y means higher up on the screen.
    for tip_idx, pip_idx in FINGER_TIP_PIP_PAIRS:
        is_up = 1 if landmarks[tip_idx][1] < landmarks[pip_idx][1] else 0
        fingers.append(is_up)

    return fingers


def classify_gesture(fingers_up: Sequence[int]) -> Gesture:
    """Map raised fingers [thumb, index, middle, ring, pinky] to a Gesture."""
    if len(fingers_up) != 5:
        return Gesture.IDLE

    _, index_up, middle_up, ring_up, pinky_up = fingers_up

    # Index finger only -> Draw
    if index_up == 1 and middle_up == 0 and ring_up == 0 and pinky_up == 0:
        return Gesture.DRAW

    # Index and middle fingers -> Select colors/tools on toolbar
    if index_up == 1 and middle_up == 1 and ring_up == 0 and pinky_up == 0:
        return Gesture.SELECT

    # Any other pose (fist, open palm, etc.) -> Idle / Pause
    return Gesture.IDLE


class HandTracker:
    """Tracks a hand in video frames using MediaPipe HandLandmarker."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        max_num_hands: int = config.MAX_NUM_HANDS,
        min_detection_confidence: float = config.MIN_HAND_DETECTION_CONFIDENCE,
        min_presence_confidence: float = config.MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = config.MIN_TRACKING_CONFIDENCE,
        stability_frames: int = config.GESTURE_STABILITY_FRAMES,
    ) -> None:
        resolved_model = str(model_path or config.MODEL_PATH)
        if not Path(resolved_model).is_file():
            raise FileNotFoundError(
                f"HandLandmarker model not found at '{resolved_model}'. "
                f"Download it from {config.MODEL_URL}"
            )

        if stability_frames < 1:
            raise ValueError("stability_frames must be at least 1")

        self.stability_frames = stability_frames
        self._last_timestamp_ms: int = -1
        self._gesture_history: Deque[Gesture] = deque(maxlen=stability_frames)
        self._stable_gesture: Gesture = Gesture.IDLE

        base_options = python.BaseOptions(model_asset_path=resolved_model)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def _next_timestamp_ms(self, timestamp_ms: Optional[int]) -> int:
        """Ensure timestamps strictly increase as required by MediaPipe VIDEO mode."""
        candidate = int(time.monotonic() * 1000) if timestamp_ms is None else int(timestamp_ms)
        if candidate <= self._last_timestamp_ms:
            candidate = self._last_timestamp_ms + 1
        self._last_timestamp_ms = candidate
        return candidate

    def _stabilize_gesture(self, raw_gesture: Gesture) -> Gesture:
        """Require consecutive agreeing frames before switching the active gesture."""
        self._gesture_history.append(raw_gesture)
        if (
            len(self._gesture_history) == self.stability_frames
            and all(item == raw_gesture for item in self._gesture_history)
        ):
            self._stable_gesture = raw_gesture
        return self._stable_gesture

    def reset_gesture_state(self) -> None:
        """Clear gesture smoothing history when no hand is visible."""
        self._gesture_history.clear()
        self._stable_gesture = Gesture.IDLE

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> HandDetectionResult:
        """Detect hand landmarks and stabilized gesture for a single BGR frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            self.reset_gesture_state()
            return HandDetectionResult()

        height, width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        ts_ms = self._next_timestamp_ms(timestamp_ms)
        detection = self._landmarker.detect_for_video(mp_image, ts_ms)

        if not detection.hand_landmarks:
            self.reset_gesture_state()
            return HandDetectionResult()

        # Use the primary detected hand (index 0).
        norm_landmarks = detection.hand_landmarks[0]
        pixel_landmarks: List[Point] = [
            (
                min(max(int(lm.x * width), 0), width - 1),
                min(max(int(lm.y * height), 0), height - 1),
            )
            for lm in norm_landmarks
        ]

        handedness_label = "Unknown"
        if detection.handedness and detection.handedness[0]:
            handedness_label = detection.handedness[0][0].category_name

        fingers = count_fingers_up(pixel_landmarks)
        raw_gesture = classify_gesture(fingers)
        stable_gesture = self._stabilize_gesture(raw_gesture)

        return HandDetectionResult(
            detected=True,
            landmarks=pixel_landmarks,
            handedness=handedness_label,
            fingers_up=fingers,
            raw_gesture=raw_gesture,
            gesture=stable_gesture,
            index_tip=pixel_landmarks[INDEX_TIP],
            middle_tip=pixel_landmarks[MIDDLE_TIP],
        )

    def draw_landmarks(
        self,
        frame_bgr: np.ndarray,
        landmarks: Sequence[Point],
    ) -> np.ndarray:
        """Draw the 21 hand keypoints and skeleton connections onto frame_bgr."""
        if len(landmarks) < 21:
            return frame_bgr

        for conn in self._connections:
            start_pt = landmarks[conn.start]
            end_pt = landmarks[conn.end]
            cv2.line(frame_bgr, start_pt, end_pt, config.LANDMARK_LINE_COLOR, 2, cv2.LINE_AA)

        for idx, point in enumerate(landmarks):
            radius = 6 if idx in FINGERTIP_INDICES else 4
            cv2.circle(frame_bgr, point, radius, config.LANDMARK_POINT_COLOR, -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, point, radius, (20, 20, 25), 1, cv2.LINE_AA)

        return frame_bgr
