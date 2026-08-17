import math
import os
import time
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

CAMERA_INDEX = 0
WINDOW_NAME = "Perfect Reaction Project"
CARD_WIDTH = 260
CARD_HEIGHT = 166
MAX_TRAIL = 18
TRIGGER_HOLD_FRAMES = 6
TRIGGER_COOLDOWN_SEC = 0.9
STICKY_STATE_SEC = 1.1
FACE_DETECTION_SCALE = 0.4
FACE_DETECTION_INTERVAL = 3

ASSET_DIR = Path(__file__).resolve().parent / "assets"
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

STATE_KEYS = {
    ord("1"): "open_palm",
    ord("2"): "peace",
    ord("3"): "point",
    ord("4"): "rock",
    ord("5"): "power",
}

REACTIONS = {
    "open_palm": {
        "title": "GENTLEMAN MODE",
        "subtitle": "formal intro energy",
        "color": (90, 220, 255),
        "assets": [ASSET_DIR / "formal_mode.jpg"],
    },
    "peace": {
        "title": "GOOD VIBES",
        "subtitle": "happy reaction card",
        "color": (90, 235, 120),
        "assets": [ASSET_DIR / "happy_mode.png", ASSET_DIR / "anime_blep.png"],
    },
    "point": {
        "title": "CALL MODE",
        "subtitle": "point to trigger phone card",
        "color": (255, 185, 72),
        "assets": [
            ASSET_DIR / "phone_mode.png",
            ASSET_DIR / "anime_think.png",
            ASSET_DIR / "monkey_point.png",
        ],
    },
    "rock": {
        "title": "BONK MODE",
        "subtitle": "chaos slipper activated",
        "color": (255, 95, 185),
        "assets": [ASSET_DIR / "slipper_mode.png", ASSET_DIR / "anime_blep.png"],
    },
    "power": {
        "title": "CHAOS MAX",
        "subtitle": "double fist special",
        "color": (195, 120, 255),
        "assets": [ASSET_DIR / "goofy_mode.png", ASSET_DIR / "monkey_shock.png"],
    },
    "idle": {
        "title": "SHOW A GESTURE",
        "subtitle": "Palm / Peace / Point / Rock / Two fists",
        "color": (180, 180, 180),
        "assets": [ASSET_DIR / "anime_think.png"],
    },
}


@dataclass
class HandInfo:
    handedness: str
    landmarks_px: list[tuple[int, int]]
    center: tuple[int, int]
    bbox: tuple[int, int, int, int]
    gesture: str


@dataclass
class VisionLabel:
    label: str
    bbox: tuple[int, int, int, int]
    color: tuple[int, int, int]
    score: float = 0.0


class TriggerStabilizer:
    def __init__(self, hold_frames=6, cooldown_sec=1.0):
        self.history = deque(maxlen=hold_frames)
        self.hold_frames = hold_frames
        self.cooldown_sec = cooldown_sec
        self.last_fire_time = 0.0
        self.active_gesture = "idle"
        self.last_non_idle_time = 0.0

    def update(self, candidate: str) -> str:
        now = time.time()
        self.history.append(candidate)

        if len(self.history) < self.hold_frames:
            return self.active_gesture

        most_common, count = Counter(self.history).most_common(1)[0]
        if most_common != "idle" and count >= self.hold_frames - 1:
            if now - self.last_fire_time >= self.cooldown_sec or most_common == self.active_gesture:
                self.active_gesture = most_common
                self.last_fire_time = now
                self.last_non_idle_time = now
        else:
            if self.active_gesture != "idle" and now - self.last_non_idle_time < STICKY_STATE_SEC:
                return self.active_gesture
            if most_common == "idle" and count >= self.hold_frames - 1:
                self.active_gesture = "idle"
        return self.active_gesture


class ParticleSystem:
    def __init__(self):
        self.particles = []

    def burst(self, origin, color, count=14, spread=1.0):
        ox, oy = origin
        for _ in range(count):
            angle = np.random.uniform(0.0, math.pi * 2.0)
            speed = np.random.uniform(1.6, 5.2) * spread
            self.particles.append(
                {
                    "x": float(ox),
                    "y": float(oy),
                    "vx": math.cos(angle) * speed,
                    "vy": math.sin(angle) * speed,
                    "life": np.random.randint(18, 34),
                    "radius": np.random.randint(2, 6),
                    "color": color,
                }
            )

    def clear(self):
        self.particles.clear()

    def update_and_draw(self, frame):
        keep = []
        frame_height, frame_width = frame.shape[:2]
        for particle in self.particles:
            particle["x"] += particle["vx"]
            particle["y"] += particle["vy"]
            particle["vy"] += 0.12
            particle["life"] -= 1
            if particle["life"] <= 0:
                continue
            keep.append(particle)
            alpha = min(1.0, particle["life"] / 18.0)
            center_x = int(particle["x"])
            center_y = int(particle["y"])
            radius = int(particle["radius"])
            padding = radius + 2
            x1 = max(0, center_x - padding)
            y1 = max(0, center_y - padding)
            x2 = min(frame_width, center_x + padding + 1)
            y2 = min(frame_height, center_y + padding + 1)
            if x1 >= x2 or y1 >= y2:
                continue

            frame_roi = frame[y1:y2, x1:x2]
            overlay = frame_roi.copy()
            cv2.circle(
                overlay,
                (center_x - x1, center_y - y1),
                radius,
                particle["color"],
                -1,
                cv2.LINE_AA,
            )
            cv2.addWeighted(
                overlay,
                alpha * 0.55,
                frame_roi,
                1.0 - alpha * 0.55,
                0.0,
                frame_roi,
            )
        self.particles = keep


class AssetLibrary:
    def __init__(self):
        self.cache: dict[str, list[np.ndarray]] = {}
        self.indices: dict[str, int] = {state: 0 for state in REACTIONS}

    def _load(self, gesture_name: str) -> list[np.ndarray]:
        if gesture_name in self.cache:
            return self.cache[gesture_name]

        loaded_images: list[np.ndarray] = []
        for path in REACTIONS[gesture_name].get("assets", []):
            if path is None or not path.exists():
                continue
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is not None:
                loaded_images.append(self._fit_cover(image, CARD_WIDTH, CARD_HEIGHT))
        self.cache[gesture_name] = loaded_images
        return loaded_images

    @staticmethod
    def _fit_cover(image, width, height):
        image_height, image_width = image.shape[:2]
        scale = max(
            width / max(1, image_width),
            height / max(1, image_height),
        )
        resized_width = max(1, int(image_width * scale))
        resized_height = max(1, int(image_height * scale))
        resized = cv2.resize(
            image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_AREA,
        )
        x_offset = max(0, (resized_width - width) // 2)
        y_offset = max(0, (resized_height - height) // 2)
        return resized[
            y_offset:y_offset + height,
            x_offset:x_offset + width,
        ].copy()

    def get(self, gesture_name: str) -> np.ndarray | None:
        images = self._load(gesture_name)
        if not images:
            return None
        index = self.indices.get(gesture_name, 0) % len(images)
        return images[index]

    def count(self, gesture_name: str) -> int:
        return len(self._load(gesture_name))

    def current_index(self, gesture_name: str) -> int:
        total = self.count(gesture_name)
        if total == 0:
            return 0
        return self.indices.get(gesture_name, 0) % total

    def cycle(self, gesture_name: str, step: int = 1):
        total = self.count(gesture_name)
        if total <= 1:
            return
        self.indices[gesture_name] = (self.current_index(gesture_name) + step) % total

    def badge(self, gesture_name: str) -> str:
        total = self.count(gesture_name)
        if total <= 1:
            return ""
        return f"{self.current_index(gesture_name) + 1}/{total}"


class PerfectReactionProject:
    def __init__(self):
        self.ensure_model()
        self.landmarker = self.create_landmarker()
        self.cap = self.open_camera(CAMERA_INDEX)
        self.asset_library = AssetLibrary()
        self.stabilizer = TriggerStabilizer(TRIGGER_HOLD_FRAMES, TRIGGER_COOLDOWN_SEC)
        self.particles = ParticleSystem()
        self.hand_trails = {"Left": deque(maxlen=MAX_TRAIL), "Right": deque(maxlen=MAX_TRAIL)}
        self.prev_state = "idle"
        self.state_started_at = time.time()
        self.video_start = time.perf_counter()
        self.manual_state: str | None = None
        self.enable_egg_detector = True
        self.enable_face_emotion = True
        self.face_detection_frame = 0
        self.cached_face_detections: list[VisionLabel] = []

        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
        self.smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")
        if any(
            cascade.empty()
            for cascade in (self.face_cascade, self.eye_cascade, self.smile_cascade)
        ):
            raise RuntimeError(
                "OpenCV Haar cascades are unavailable. Reinstall dependencies with "
                "'pip install -r requirements.txt'."
            )

    def open_camera(self, camera_index: int):
        if os.name == "nt":
            cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(camera_index)
        else:
            cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap

    def ensure_model(self):
        if MODEL_PATH.exists():
            return
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        try:
            print("[INFO] Downloading MediaPipe hand model...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print(f"[INFO] Model saved to {MODEL_PATH}")
        except Exception as exc:
            raise RuntimeError(
                "Could not download the MediaPipe Hand Landmarker model automatically. "
                f"Download failed with: {exc}.\n\n"
                f"Create this folder if needed: {MODEL_DIR}\n"
                f"Then place 'hand_landmarker.task' here: {MODEL_PATH}"
            ) from exc

    def create_landmarker(self):
        base_options = mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.65,
            min_hand_presence_confidence=0.65,
            min_tracking_confidence=0.65,
        )
        return vision.HandLandmarker.create_from_options(options)

    def finger_states(self, lm, handedness):
        fingers = {}
        if handedness == "Right":
            fingers["thumb"] = lm[4][0] < lm[3][0]
        else:
            fingers["thumb"] = lm[4][0] > lm[3][0]

        fingers["index"] = lm[8][1] < lm[6][1]
        fingers["middle"] = lm[12][1] < lm[10][1]
        fingers["ring"] = lm[16][1] < lm[14][1]
        fingers["pinky"] = lm[20][1] < lm[18][1]
        return fingers

    def classify_gesture(self, lm, handedness):
        fingers = self.finger_states(lm, handedness)
        open_count = sum(int(v) for v in fingers.values())

        if fingers["index"] and fingers["middle"] and fingers["ring"] and fingers["pinky"]:
            return "open_palm"
        if fingers["index"] and fingers["middle"] and not fingers["ring"] and not fingers["pinky"]:
            return "peace"
        if fingers["index"] and not fingers["middle"] and not fingers["ring"] and not fingers["pinky"]:
            return "point"
        if fingers["index"] and fingers["pinky"] and not fingers["middle"] and not fingers["ring"]:
            return "rock"
        if open_count <= 1:
            return "fist"
        return "idle"

    def parse_hands(self, frame_bgr):
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.perf_counter() - self.video_start) * 1000)
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        hands = []

        hand_landmarks_list = getattr(result, "hand_landmarks", [])
        handedness_list = getattr(result, "handedness", [])
        if not hand_landmarks_list:
            return hands, result

        for idx, hand_landmarks in enumerate(hand_landmarks_list):
            handedness = "Right"
            if idx < len(handedness_list) and handedness_list[idx]:
                category = handedness_list[idx][0]
                handedness = (
                    getattr(category, "category_name", None)
                    or getattr(category, "display_name", None)
                    or "Right"
                )

            pts = []
            xs = []
            ys = []
            for landmark in hand_landmarks:
                px = int(landmark.x * width)
                py = int(landmark.y * height)
                pts.append((px, py))
                xs.append(px)
                ys.append(py)

            center = (int(sum(xs) / len(xs)), int(sum(ys) / len(ys)))
            bbox = (
                max(min(xs) - 24, 0),
                max(min(ys) - 24, 0),
                min(max(xs) + 24, width - 1),
                min(max(ys) + 24, height - 1),
            )
            gesture = self.classify_gesture(pts, handedness)
            hands.append(HandInfo(handedness, pts, center, bbox, gesture))
        return hands, result

    def choose_state(self, hands):
        if len(hands) >= 2 and all(hand.gesture == "fist" for hand in hands[:2]):
            return "power"
        for hand in hands:
            if hand.gesture in {"open_palm", "peace", "point", "rock"}:
                return hand.gesture
        return "idle"

    def draw_hand_skeleton(self, frame, landmark_list):
        h, w = frame.shape[:2]
        pts = []
        for landmark in landmark_list:
            pts.append((int(landmark.x * w), int(landmark.y * h)))

        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (255, 170, 70), 2, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(frame, pt, 3, (70, 220, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 5, (255, 255, 255), 1, cv2.LINE_AA)

    def draw_landmarks(self, frame, hands, mp_result):
        hand_landmarks_list = getattr(mp_result, "hand_landmarks", [])
        for hand_landmarks in hand_landmarks_list:
            self.draw_hand_skeleton(frame, hand_landmarks)

        visible_hands = {hand.handedness for hand in hands}
        for handedness, points in self.hand_trails.items():
            if handedness not in visible_hands:
                points.clear()

        for hand in hands:
            x1, y1, x2, y2 = hand.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"{hand.handedness} | {hand.gesture}",
                (x1, max(24, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            self.hand_trails[hand.handedness].append(hand.center)

        for points in self.hand_trails.values():
            pts = list(points)
            for index in range(1, len(pts)):
                alpha = index / max(1, len(pts) - 1)
                thickness = max(1, int(7 * alpha))
                cv2.line(frame, pts[index - 1], pts[index], (80, 180, 255), thickness, cv2.LINE_AA)

    def detect_eggs(self, frame) -> list[VisionLabel]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        white_mask = cv2.inRange(hsv, (0, 0, 80), (180, 95, 255))
        brown_mask = cv2.inRange(hsv, (5, 25, 35), (35, 220, 245))
        mask = cv2.bitwise_or(white_mask, brown_mask)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[VisionLabel] = []
        frame_h, frame_w = frame.shape[:2]

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 1800 or len(contour) < 5:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            if w < 32 or h < 42 or w > frame_w * 0.65 or h > frame_h * 0.85:
                continue

            aspect = w / float(max(h, 1))
            if not 0.42 <= aspect <= 1.12:
                continue

            ellipse = cv2.fitEllipse(contour)
            (_, _), (ew, eh), _ = ellipse
            ellipse_area = math.pi * max(ew, 1.0) * max(eh, 1.0) / 4.0
            fill_ratio = area / max(ellipse_area, 1.0)
            extent = area / float(max(w * h, 1))
            solidity = area / float(max(cv2.contourArea(cv2.convexHull(contour)), 1.0))

            if not 0.55 <= fill_ratio <= 1.12:
                continue
            if extent < 0.48 or solidity < 0.92:
                continue

            score = float(np.clip(0.45 + (extent - 0.48) * 1.6 + (solidity - 0.92) * 2.0, 0.45, 0.99))
            detections.append(VisionLabel("egg", (x, y, x + w, y + h), (70, 255, 255), score))

        detections.sort(key=lambda det: det.score, reverse=True)
        return detections[:3]

    def detect_face_emotions(self, frame) -> list[VisionLabel]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        analysis_gray = cv2.resize(
            gray,
            None,
            fx=FACE_DETECTION_SCALE,
            fy=FACE_DETECTION_SCALE,
            interpolation=cv2.INTER_AREA,
        )
        faces = self.face_cascade.detectMultiScale(
            analysis_gray,
            scaleFactor=1.12,
            minNeighbors=6,
            minSize=(
                max(1, int(90 * FACE_DETECTION_SCALE)),
                max(1, int(90 * FACE_DETECTION_SCALE)),
            ),
        )

        detections: list[VisionLabel] = []
        for (x, y, w, h) in faces:
            inverse_scale = 1.0 / FACE_DETECTION_SCALE
            x = round(x * inverse_scale)
            y = round(y * inverse_scale)
            w = round(w * inverse_scale)
            h = round(h * inverse_scale)
            face_roi = gray[y:y + h, x:x + w]
            upper = face_roi[: max(1, int(h * 0.55)), :]
            lower_y = int(h * 0.42)
            lower = face_roi[lower_y:, :]

            eyes = self.eye_cascade.detectMultiScale(
                upper,
                scaleFactor=1.1,
                minNeighbors=7,
                minSize=(max(12, w // 10), max(12, h // 10)),
            )
            smiles = self.smile_cascade.detectMultiScale(
                lower,
                scaleFactor=1.7,
                minNeighbors=20,
                minSize=(max(25, w // 5), max(18, h // 8)),
            )

            emotion = "neutral"
            color = (220, 220, 220)
            score = 0.52

            if len(smiles) > 0:
                _, _, sw, sh = max(smiles, key=lambda item: item[2] * item[3])
                smile_ratio = (sw * sh) / float(max(w * h, 1))
                if smile_ratio > 0.055:
                    emotion = "happy"
                    color = (80, 255, 120)
                    score = min(0.98, 0.65 + smile_ratio * 2.2)
                else:
                    emotion = "smile"
                    color = (120, 235, 255)
                    score = 0.62
            elif len(eyes) >= 2:
                eye_height = float(np.mean([eh for (_, _, _, eh) in eyes[:2]]))
                eye_ratio = eye_height / float(max(h, 1))
                if eye_ratio > 0.115:
                    emotion = "surprised"
                    color = (255, 210, 90)
                    score = min(0.92, 0.60 + eye_ratio * 1.8)
                else:
                    emotion = "neutral"
                    color = (220, 220, 220)
                    score = 0.58
            elif len(eyes) == 0:
                emotion = "sleepy"
                color = (200, 160, 255)
                score = 0.55

            bbox = (x, y, x + w, y + h)
            detections.append(VisionLabel(f"face: {emotion}", bbox, color, score))

        return detections

    def get_face_detections(self, frame) -> list[VisionLabel]:
        if not self.enable_face_emotion:
            self.cached_face_detections = []
            self.face_detection_frame = 0
            return []

        if self.face_detection_frame % FACE_DETECTION_INTERVAL == 0:
            self.cached_face_detections = self.detect_face_emotions(frame)
        self.face_detection_frame += 1
        return self.cached_face_detections

    def draw_detection_labels(self, frame, detections: list[VisionLabel]):
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), det.color, 2, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.35, frame, 0.65, 0.0, frame)

            label_text = f"{det.label} {int(det.score * 100)}%"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            bubble_y1 = max(8, y1 - th - 18)
            bubble_y2 = bubble_y1 + th + 12
            bubble_x2 = min(frame.shape[1] - 8, x1 + tw + 18)
            bubble_x1 = max(8, bubble_x2 - (tw + 18))

            bubble = frame.copy()
            cv2.rectangle(bubble, (bubble_x1, bubble_y1), (bubble_x2, bubble_y2), det.color, -1, cv2.LINE_AA)
            cv2.rectangle(bubble, (bubble_x1, bubble_y1), (bubble_x2, bubble_y2), (255, 255, 255), 2, cv2.LINE_AA)
            cv2.addWeighted(bubble, 0.28, frame, 0.72, 0.0, frame)
            cv2.putText(
                frame,
                label_text,
                (bubble_x1 + 8, bubble_y2 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    def make_gradient(self, width, height, color):
        b, g, r = color
        y = np.linspace(0, 1, height, dtype=np.float32).reshape(-1, 1)
        x = np.linspace(0, 1, width, dtype=np.float32).reshape(1, -1)
        panel = np.zeros((height, width, 3), dtype=np.uint8)
        panel[:, :, 0] = np.clip((b * 0.25) + 70 + 100 * x + 10 * y, 0, 255)
        panel[:, :, 1] = np.clip((g * 0.28) + 35 + 90 * (1 - y) + 10 * x, 0, 255)
        panel[:, :, 2] = np.clip((r * 0.30) + 50 + 80 * (1 - x) + 25 * y, 0, 255)
        return panel

    def rounded_mask(self, width, height, radius):
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.rectangle(mask, (radius, 0), (width - radius, height), 255, -1)
        cv2.rectangle(mask, (0, radius), (width, height - radius), 255, -1)
        cv2.circle(mask, (radius, radius), radius, 255, -1)
        cv2.circle(mask, (width - radius, radius), radius, 255, -1)
        cv2.circle(mask, (radius, height - radius), radius, 255, -1)
        cv2.circle(mask, (width - radius, height - radius), radius, 255, -1)
        return mask

    def alpha_blit(self, frame, overlay, x, y, alpha_mask=None):
        oh, ow = overlay.shape[:2]
        fh, fw = frame.shape[:2]
        if x >= fw or y >= fh or x + ow <= 0 or y + oh <= 0:
            return

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(fw, x + ow)
        y2 = min(fh, y + oh)

        overlay_crop = overlay[y1 - y:y2 - y, x1 - x:x2 - x]
        frame_roi = frame[y1:y2, x1:x2]

        if alpha_mask is None:
            frame[y1:y2, x1:x2] = overlay_crop
            return

        alpha = alpha_mask[y1 - y:y2 - y, x1 - x:x2 - x].astype(np.float32) / 255.0
        alpha = alpha[:, :, None]
        blended = overlay_crop.astype(np.float32) * alpha + frame_roi.astype(np.float32) * (1.0 - alpha)
        frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

    def draw_card(self, gesture_name, elapsed_sec):
        style = REACTIONS[gesture_name]
        color = style["color"]
        panel = self.make_gradient(CARD_WIDTH, CARD_HEIGHT, color)

        asset = self.asset_library.get(gesture_name)
        if asset is not None:
            panel = cv2.addWeighted(asset, 0.78, panel, 0.22, 0.0)

        top = panel.copy()
        cv2.rectangle(top, (0, 0), (CARD_WIDTH, 38), (0, 0, 0), -1)
        cv2.rectangle(top, (0, CARD_HEIGHT - 42), (CARD_WIDTH, CARD_HEIGHT), (0, 0, 0), -1)
        cv2.addWeighted(top, 0.42, panel, 0.58, 0.0, panel)

        shimmer_x = int((elapsed_sec * 180) % (CARD_WIDTH + 90)) - 90
        shimmer = panel.copy()
        pts = np.array(
            [[shimmer_x, 0], [shimmer_x + 50, 0], [shimmer_x + 90, CARD_HEIGHT], [shimmer_x + 40, CARD_HEIGHT]]
        )
        cv2.fillConvexPoly(shimmer, pts, (255, 255, 255), cv2.LINE_AA)
        cv2.addWeighted(shimmer, 0.10, panel, 0.90, 0.0, panel)

        radius = 22
        mask = self.rounded_mask(CARD_WIDTH, CARD_HEIGHT, radius)
        border = panel.copy()
        cv2.rectangle(border, (3, 3), (CARD_WIDTH - 4, CARD_HEIGHT - 4), color, 2, cv2.LINE_AA)
        cv2.rectangle(border, (9, 9), (CARD_WIDTH - 10, CARD_HEIGHT - 10), (255, 255, 255), 1, cv2.LINE_AA)
        panel = cv2.addWeighted(border, 0.96, panel, 0.04, 0.0)

        pulse = 0.50 + 0.20 * math.sin(elapsed_sec * 5.0)
        glow = panel.copy()
        cv2.rectangle(glow, (0, 0), (CARD_WIDTH - 1, CARD_HEIGHT - 1), color, 6, cv2.LINE_AA)
        panel = cv2.addWeighted(glow, pulse * 0.20, panel, 1.0 - pulse * 0.20, 0.0)

        cv2.putText(panel, style["title"], (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(panel, style["subtitle"], (14, CARD_HEIGHT - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

        badge = self.asset_library.badge(gesture_name)
        if badge:
            cv2.putText(panel, badge, (CARD_WIDTH - 56, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        progress = min(1.0, elapsed_sec / max(0.8, STICKY_STATE_SEC))
        bar_x1 = 14
        bar_y = CARD_HEIGHT - 50
        bar_x2 = CARD_WIDTH - 14
        cv2.line(panel, (bar_x1, bar_y), (bar_x2, bar_y), (70, 70, 70), 6, cv2.LINE_AA)
        cv2.line(panel, (bar_x1, bar_y), (int(bar_x1 + (bar_x2 - bar_x1) * progress), bar_y), color, 6, cv2.LINE_AA)
        return panel, mask

    def draw_arrow(self, frame, start, end, color):
        shadow = (20, 20, 20)
        cv2.arrowedLine(frame, (start[0] + 2, start[1] + 2), (end[0] + 2, end[1] + 2), shadow, 5, cv2.LINE_AA, tipLength=0.08)
        cv2.arrowedLine(frame, start, end, color, 3, cv2.LINE_AA, tipLength=0.08)

    def draw_label_bubble(self, frame, center, text, color):
        x, y = center
        box_width = max(130, 14 * len(text))
        box_height = 44
        x1 = max(12, x - box_width // 2)
        y1 = max(12, y - 78)
        x2 = min(frame.shape[1] - 12, x1 + box_width)
        y2 = min(frame.shape[0] - 12, y1 + box_height)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1, cv2.LINE_AA)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.28, frame, 0.72, 0.0, frame)
        cv2.putText(frame, text, (x1 + 12, y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

    def apply_grade(self, frame, state):
        height, width = frame.shape[:2]
        overlay = frame.copy()
        color = REACTIONS[state]["color"]
        cv2.rectangle(overlay, (0, 0), (width, 44), (0, 0, 0), -1)
        cv2.rectangle(overlay, (0, height - 42), (width, height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0.0, frame)

        tint = np.zeros_like(frame)
        tint[:, :, 0] = color[0]
        tint[:, :, 1] = color[1]
        tint[:, :, 2] = color[2]
        cv2.addWeighted(tint, 0.06 if state != "idle" else 0.02, frame, 0.94 if state != "idle" else 0.98, 0.0, frame)

        lines = np.zeros_like(frame)
        lines[::4, :, :] = 10
        cv2.addWeighted(lines, 0.08, frame, 0.92, 0.0, frame)

    def draw_hud(self, frame, state, fps, egg_count, face_count):
        style = REACTIONS[state]
        mode_text = self.manual_state.upper() if self.manual_state else "LIVE"
        cv2.putText(frame, "REC", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (20, 20, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, (62, 22), 6, (20, 20, 255), -1, cv2.LINE_AA)
        cv2.putText(frame, f"State: {style['title']}", (92, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"FPS {fps:.1f}", (frame.shape[1] - 118, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Mode: {mode_text}", (18, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (240, 240, 240), 2, cv2.LINE_AA)

        egg_text = f"Egg detector [{'ON' if self.enable_egg_detector else 'OFF'}] : {egg_count}"
        face_text = f"Face emotion [{'ON' if self.enable_face_emotion else 'OFF'}] : {face_count}"
        cv2.putText(frame, egg_text, (18, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (180, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, face_text, (18, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (220, 220, 255), 2, cv2.LINE_AA)

        help_text = "0 live | 1-5 states | n/b assets | e egg | f emotion | r clear | q quit"
        cv2.putText(frame, help_text, (16, frame.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1, cv2.LINE_AA)

    def render_state(self, frame, hands, state, now):
        card, mask = self.draw_card(state, now - self.state_started_at if state != "idle" else 0.0)
        if state == "idle":
            self.alpha_blit(frame, card, 18, 124, mask)
            return

        anim_t = min(1.0, (now - self.state_started_at) / 0.35)
        ease = 1.0 - (1.0 - anim_t) ** 3
        card_x = int(-CARD_WIDTH + (24 + CARD_WIDTH) * ease)
        card_y = 126
        self.alpha_blit(frame, card, card_x, card_y, mask)

        style = REACTIONS[state]
        if state == "power" and len(hands) >= 2:
            targets = [hands[0].center, hands[1].center]
        elif hands:
            targets = [hands[0].center]
        else:
            targets = []

        for target in targets:
            self.draw_arrow(frame, (card_x + CARD_WIDTH - 10, card_y + CARD_HEIGHT // 2), target, style["color"])
            self.draw_label_bubble(frame, target, style["title"], style["color"])

    def trigger_state_fx(self, state, hands, now):
        self.state_started_at = now
        self.asset_library.cycle(state, 1)
        if state == "idle":
            return
        style = REACTIONS[state]
        if state == "power" and len(hands) >= 2:
            self.particles.burst(hands[0].center, style["color"], count=20, spread=1.1)
            self.particles.burst(hands[1].center, style["color"], count=20, spread=1.1)
        else:
            origin = hands[0].center if hands else (230, 220)
            self.particles.burst(origin, style["color"], count=18)

    def handle_key(self, key, stable_state, now):
        if key in (27, ord("q"), ord("Q")):
            return False

        if key == ord("0"):
            self.manual_state = None
        elif key in STATE_KEYS:
            chosen = STATE_KEYS[key]
            if self.manual_state == chosen:
                self.asset_library.cycle(chosen, 1)
            self.manual_state = chosen
            self.trigger_state_fx(chosen, [], now)
            self.prev_state = chosen
        elif key in (ord("n"), ord("N")):
            target_state = self.manual_state or stable_state
            self.asset_library.cycle(target_state, 1)
        elif key in (ord("b"), ord("B")):
            target_state = self.manual_state or stable_state
            self.asset_library.cycle(target_state, -1)
        elif key in (ord("r"), ord("R")):
            self.particles.clear()
        elif key in (ord("e"), ord("E")):
            self.enable_egg_detector = not self.enable_egg_detector
        elif key in (ord("f"), ord("F")):
            self.enable_face_emotion = not self.enable_face_emotion
        return True

    def run(self):
        if not self.cap.isOpened():
            raise RuntimeError("Could not open webcam. Check CAMERA_INDEX or webcam permissions.")

        prev_time = time.time()
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                now = time.time()

                hands, mp_result = self.parse_hands(frame)
                raw_state = self.choose_state(hands)
                stable_state = self.manual_state or self.stabilizer.update(raw_state)

                if stable_state != self.prev_state:
                    self.trigger_state_fx(stable_state, hands, now)
                self.prev_state = stable_state

                egg_detections = self.detect_eggs(frame) if self.enable_egg_detector else []
                face_detections = self.get_face_detections(frame)

                self.apply_grade(frame, stable_state)
                self.draw_landmarks(frame, hands, mp_result)
                self.render_state(frame, hands, stable_state, now)

                if stable_state in {"rock", "power", "peace", "point"}:
                    style = REACTIONS[stable_state]
                    for hand in hands[: 2 if stable_state == "power" else 1]:
                        self.particles.burst(hand.center, style["color"], count=2, spread=0.8)

                self.draw_detection_labels(frame, egg_detections + face_detections)

                self.particles.update_and_draw(frame)

                fps = 1.0 / max(1e-6, now - prev_time)
                prev_time = now
                self.draw_hud(frame, stable_state, fps, len(egg_detections), len(face_detections))

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if not self.handle_key(key, stable_state, now):
                    break
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            self.landmarker.close()


def main():
    app = PerfectReactionProject()
    app.run()


if __name__ == "__main__":
    main()
