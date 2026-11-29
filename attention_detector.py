"""
attention_detector.py — Study buddy, step 3: notice when you get distracted.

Three parts, from simple to fiddly:

  FocusTracker      Pure logic, no camera. Takes "what the camera saw this frame"
                    and decides: focused, phone, looking away, or away from desk.
                    It judges the last several seconds as a whole, so a glance,
                    a blink or one bad frame never triggers anything.

  PhoneDetector     Runs YOLO26n (exported to ONNX) to spot a phone in the frame.

  AttentionDetector Opens the webcam on a background thread, runs MediaPipe
                    (face, head angle, eyes) and the phone detector on each frame,
                    feeds FocusTracker, and sends Qt signals to the viewer.

Privacy: frames are processed in memory and thrown away. Nothing is saved.
"""

import math
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage

# ---------------- focus states ----------------

FOCUSED = "focused"
PHONE = "phone"
LOOKING_AWAY = "looking_away"
AWAY = "away"
CALIBRATING = "calibrating"

STATE_LABELS = {
    FOCUSED: "👀 Focused",
    PHONE: "📱 On your phone",
    LOOKING_AWAY: "↪ Looking away",
    AWAY: "🚶 Away from desk",
    CALIBRATING: "🎯 Calibrating... look at the page",
}

ALERT_MESSAGES = {
    PHONE: "Looks like you're on your phone. Back to your page?",
    LOOKING_AWAY: "You've been looking away for a while. Back to the page?",
}


# ---------------- 1. the decision logic ----------------

@dataclass
class Observation:
    """What the camera saw in one frame."""
    face: bool              # is a face visible?
    yaw: float = 0.0        # head turned left/right, degrees
    pitch: float = 0.0      # head tilted up/down, degrees
    phone: bool = False     # is a phone visible anywhere in the frame?
    eyes_down: float = 0.0  # 0-1, how far down the eyes are looking


class SlidingWindow:
    """Remembers yes/no answers for the last few seconds."""

    def __init__(self, seconds):
        self.seconds = seconds
        self.items = deque()   # (time, True/False)

    def add(self, now, value):
        self.items.append((now, value))
        while self.items and self.items[0][0] < now - self.seconds:
            self.items.popleft()

    def fraction(self, now):
        """Share of the window that was True. 0 until the window is mostly filled."""
        if not self.items or now - self.items[0][0] < self.seconds * 0.8:
            return 0.0
        return sum(v for _, v in self.items) / len(self.items)

    def clear(self):
        self.items.clear()


class FocusTracker:
    # ---- Tweak these to make it stricter or more relaxed ----
    CALIBRATION_SECONDS = 5   # at the start, learn what "looking at the page" looks like

    YAW_LIMIT = 35            # degrees left/right from your normal position
    PITCH_LIMIT = 30          # degrees up/down from your normal position
    EYES_DOWN_LIMIT = 0.35    # how much further down than normal your eyes must look

    PHONE_WINDOW = 4          # seconds...
    PHONE_SHARE = 0.6         # ...and how much of them you must be using the phone
    LOOK_AWAY_WINDOW = 10
    LOOK_AWAY_SHARE = 0.8
    AWAY_WINDOW = 10
    AWAY_SHARE = 0.9

    BASELINE_DRIFT = 0.005    # how quickly "normal" follows your posture (per frame)

    def __init__(self):
        self.reset()

    def reset(self):
        """Start over, including calibration (e.g. after you move your chair)."""
        self.state = CALIBRATING
        self.start_time = None
        self.baseline = None            # (yaw, pitch, eyes_down) when looking at the page
        self._samples = []
        self.phone_window = SlidingWindow(self.PHONE_WINDOW)
        self.turned_window = SlidingWindow(self.LOOK_AWAY_WINDOW)
        self.away_window = SlidingWindow(self.AWAY_WINDOW)
        self.debug = {}                 # numbers shown in the camera preview

    def update(self, obs, now):
        """
        Feed one observation. Returns (state, alert_message).
        alert_message is only set at the moment you *become* distracted.
        """
        if self.start_time is None:
            self.start_time = now

        # --- calibration: learn your normal head angle and eye position ---
        if self.baseline is None:
            if obs.face and not obs.phone:
                self._samples.append((obs.yaw, obs.pitch, obs.eyes_down))
            if now - self.start_time >= self.CALIBRATION_SECONDS and len(self._samples) >= 5:
                yaws, pitches, eyes = zip(*self._samples)
                self.baseline = [float(np.median(yaws)), float(np.median(pitches)),
                                 float(np.median(eyes))]
                self.state = FOCUSED
            return self.state, None

        # --- is the reader looking at the page right now? ---
        base_yaw, base_pitch, base_eyes = self.baseline
        d_yaw, d_pitch = obs.yaw - base_yaw, obs.pitch - base_pitch
        looking = (obs.face and abs(d_yaw) <= self.YAW_LIMIT
                   and abs(d_pitch) <= self.PITCH_LIMIT)
        eyes_down = obs.face and (obs.eyes_down - base_eyes) > self.EYES_DOWN_LIMIT

        # A phone only counts if you're actually looking at it, not just
        # because it's lying on the desk in view of the camera.
        using_phone = obs.phone and (not looking or eyes_down)

        self.phone_window.add(now, using_phone)
        self.turned_window.add(now, obs.face and not looking)
        self.away_window.add(now, not obs.face)

        # --- decide, most serious first ---
        if self.phone_window.fraction(now) >= self.PHONE_SHARE:
            new_state = PHONE
        elif self.away_window.fraction(now) >= self.AWAY_SHARE:
            new_state = AWAY
        elif self.turned_window.fraction(now) >= self.LOOK_AWAY_SHARE:
            new_state = LOOKING_AWAY
        else:
            new_state = FOCUSED

        # Slowly follow your posture while you're reading normally, so
        # slouching over an hour doesn't turn into "looking away".
        if looking and new_state == FOCUSED:
            current = (obs.yaw, obs.pitch, obs.eyes_down)
            self.baseline = [b + self.BASELINE_DRIFT * (c - b)
                             for b, c in zip(self.baseline, current)]

        self.debug = {"yaw": d_yaw, "pitch": d_pitch, "looking": looking,
                      "phone": obs.phone, "eyes": obs.eyes_down - base_eyes}

        alert = None
        if new_state != self.state and new_state in ALERT_MESSAGES:
            alert = ALERT_MESSAGES[new_state]
        self.state = new_state
        return new_state, alert


# ---------------- 2. phone detection (YOLO26n via ONNX) ----------------

PHONE_CLASS = 67  # "cell phone" in the COCO dataset YOLO was trained on


class PhoneDetector:
    def __init__(self, model_path, confidence=0.5):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.size = model_input.shape[2]      # 320: the size we exported at
        self.confidence = confidence

    def letterbox(self, frame):
        """Shrink the frame to size x size without stretching it (pad with grey)."""
        h, w = frame.shape[:2]
        scale = self.size / max(h, w)
        resized = cv2.resize(frame, (int(w * scale), int(h * scale)))
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        top = (self.size - resized.shape[0]) // 2
        left = (self.size - resized.shape[1]) // 2
        canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
        return canvas

    def phone_score(self, frame_bgr):
        """Highest 'cell phone' confidence anywhere in the frame (0 to 1)."""
        img = self.letterbox(frame_bgr)
        blob = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255  # BGR->RGB, HWC->CHW
        output = self.session.run(None, {self.input_name: blob})[0][0]  # shape (84, boxes)
        return float(output[4 + PHONE_CLASS].max())                     # rows 0-3 are box coords

    def has_phone(self, frame_bgr):
        return self.phone_score(frame_bgr) >= self.confidence


# ---------------- 3. face, head angle and eyes (MediaPipe) ----------------

def make_face_landmarker(model_path):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,                 # gives us "eyes looking down"
        output_facial_transformation_matrixes=True,   # gives us head rotation
    )
    return mp, vision.FaceLandmarker.create_from_options(options)


def read_face(result):
    """Return (face_found, yaw, pitch, eyes_down) from a MediaPipe result."""
    if not result.face_landmarks or not result.facial_transformation_matrixes:
        return False, 0.0, 0.0, 0.0

    # Which way is the face pointing? Take the face's forward axis from the
    # rotation and measure its left/right and up/down angles. Using abs(z)
    # avoids the +/-180 degree jumps that made the old version flag you.
    rotation = np.array(result.facial_transformation_matrixes[0])[:3, :3]
    fx, fy, fz = rotation[:, 2]
    yaw = math.degrees(math.atan2(fx, abs(fz)))
    pitch = math.degrees(math.atan2(fy, abs(fz)))

    eyes_down = 0.0
    if result.face_blendshapes:
        scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
        eyes_down = (scores.get("eyeLookDownLeft", 0) + scores.get("eyeLookDownRight", 0)) / 2

    return True, yaw, pitch, eyes_down


# ---------------- 4. the webcam loop ----------------

class AttentionDetector(QObject):
    state_changed = Signal(str)     # one of the state constants above
    alert = Signal(str)             # a message to show the reader
    preview = Signal(QImage)        # small camera image for the preview box
    error = Signal(str)             # something went wrong (no camera, missing model...)

    TARGET_FPS = 15
    PHONE_CHECK_EVERY = 3           # run YOLO every Nth frame (it's the slow part)

    def __init__(self, models_folder):
        super().__init__()
        self.models_folder = Path(models_folder)
        self.tracker = FocusTracker()
        self.camera_index = 0
        self.show_preview = False
        self._running = False
        self._thread = None

    @property
    def running(self):
        return self._running

    def start(self, camera_index=0):
        if self._running:
            return
        self.camera_index = camera_index
        self.tracker.reset()
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None

    def recalibrate(self):
        self.tracker.reset()
        self.state_changed.emit(CALIBRATING)

    def _run(self):
        try:
            self._loop()
        except Exception as e:      # report instead of dying silently
            self.error.emit(f"Webcam stopped: {e}")
        finally:
            self._running = False

    def _loop(self):
        face_model = self.models_folder / "face_landmarker.task"
        phone_model = self.models_folder / "yolo26n.onnx"
        for path in (face_model, phone_model):
            if not path.exists():
                self.error.emit(f"Missing model file:\n{path}")
                return

        mp, landmarker = make_face_landmarker(face_model)
        phones = PhoneDetector(phone_model)

        # DirectShow opens webcams faster and more reliably on Windows.
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        camera = cv2.VideoCapture(self.camera_index, backend)
        if not camera.isOpened():
            self.error.emit("Couldn't open the webcam. Is another app using it?")
            landmarker.close()
            return

        self.state_changed.emit(CALIBRATING)
        last_state = CALIBRATING
        phone_seen = False
        frame_number = 0
        last_timestamp = 0

        try:
            while self._running:
                loop_start = time.monotonic()
                ok, frame = camera.read()
                if not ok:
                    time.sleep(0.1)
                    continue
                frame = cv2.flip(frame, 1)   # mirror, so the preview feels natural

                # Face + head angle. VIDEO mode needs ever-increasing timestamps.
                timestamp = max(int(loop_start * 1000), last_timestamp + 1)
                last_timestamp = timestamp
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)
                face, yaw, pitch, eyes_down = read_face(result)

                # Phone check every few frames; reuse the last answer in between.
                if frame_number % self.PHONE_CHECK_EVERY == 0:
                    phone_seen = phones.has_phone(frame)

                state, message = self.tracker.update(
                    Observation(face=face, yaw=yaw, pitch=pitch,
                                phone=phone_seen, eyes_down=eyes_down),
                    loop_start)
                if state != last_state:
                    self.state_changed.emit(state)
                    last_state = state
                if message:
                    self.alert.emit(message)

                if self.show_preview and frame_number % 3 == 0:
                    self.preview.emit(self._make_preview(rgb, state, self.tracker.debug))

                frame_number += 1
                # Don't run faster than needed; leaves CPU for everything else.
                spare = 1 / self.TARGET_FPS - (time.monotonic() - loop_start)
                if spare > 0:
                    time.sleep(spare)
        finally:
            camera.release()
            landmarker.close()

    @staticmethod
    def _make_preview(rgb, state, debug):
        """Small camera image with a coloured border and the numbers behind the decision."""
        small = cv2.resize(rgb, (240, 180))
        colour = (60, 180, 75) if state in (FOCUSED, CALIBRATING) else (230, 60, 60)
        cv2.rectangle(small, (0, 0), (239, 179), colour, 4)
        if debug:
            lines = [
                f"turn {debug['yaw']:+.0f}  tilt {debug['pitch']:+.0f}",
                f"eyes {debug['eyes']:+.2f}  phone {'yes' if debug['phone'] else 'no'}",
                "looking" if debug["looking"] else "not looking",
            ]
            for i, line in enumerate(lines):
                y = 18 + i * 16
                cv2.putText(small, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
                cv2.putText(small, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        h, w, _ = small.shape
        # .copy() so the image owns its memory after this function returns
        return QImage(small.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
