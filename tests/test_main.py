from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

import main


class FakeCascade:
    def __init__(self, detections=()):
        self.detections = np.asarray(detections, dtype=np.int32)
        self.last_shape = None

    def detectMultiScale(self, image, **_kwargs):
        self.last_shape = image.shape
        return self.detections


def test_particle_renderer_limits_changes_to_particle_region():
    particles = main.ParticleSystem()
    particles.particles = [
        {
            "x": 20.0,
            "y": 20.0,
            "vx": 0.0,
            "vy": 0.0,
            "life": 10,
            "radius": 4,
            "color": (100, 200, 250),
        }
    ]
    frame = np.zeros((40, 40, 3), dtype=np.uint8)

    particles.update_and_draw(frame)

    assert np.any(frame[14:27, 14:27])
    assert not np.any(frame[:10])
    assert not np.any(frame[:, :10])
    assert particles.particles[0]["life"] == 9


def test_asset_library_caches_card_sized_images():
    assets = main.AssetLibrary()

    first = assets.get("peace")
    second = assets.get("peace")

    assert first is not None
    assert first.shape[:2] == (main.CARD_HEIGHT, main.CARD_WIDTH)
    assert first is second


def test_face_detection_scales_boxes_back_to_full_frame():
    app = main.PerfectReactionProject.__new__(main.PerfectReactionProject)
    app.face_cascade = FakeCascade([(10, 20, 30, 40)])
    app.eye_cascade = FakeCascade()
    app.smile_cascade = FakeCascade()
    frame = np.zeros((200, 400, 3), dtype=np.uint8)

    detections = app.detect_face_emotions(frame)

    assert app.face_cascade.last_shape == (80, 160)
    assert detections[0].bbox == (25, 50, 100, 150)


def test_face_detection_cache_refreshes_on_interval():
    app = main.PerfectReactionProject.__new__(main.PerfectReactionProject)
    app.enable_face_emotion = True
    app.face_detection_frame = 0
    app.cached_face_detections = []
    expected = [main.VisionLabel("face: neutral", (1, 2, 3, 4), (0, 0, 0))]
    app.detect_face_emotions = Mock(return_value=expected)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    results = [app.get_face_detections(frame) for _ in range(5)]

    assert all(result == expected for result in results)
    assert app.detect_face_emotions.call_count == 2

    app.enable_face_emotion = False
    assert app.get_face_detections(frame) == []
    assert app.face_detection_frame == 0


def test_hand_trail_persists_until_hand_disappears():
    app = main.PerfectReactionProject.__new__(main.PerfectReactionProject)
    app.hand_trails = {
        "Left": deque(maxlen=main.MAX_TRAIL),
        "Right": deque(maxlen=main.MAX_TRAIL),
    }
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    result = SimpleNamespace(hand_landmarks=[])

    for center in ((40, 50), (50, 55)):
        hand = main.HandInfo("Left", [], center, (20, 20, 80, 90), "peace")
        app.draw_landmarks(frame, [hand], result)

    assert list(app.hand_trails["Left"]) == [(40, 50), (50, 55)]

    app.draw_landmarks(frame, [], result)
    assert list(app.hand_trails["Left"]) == []


def test_required_haar_cascades_are_installed():
    filenames = (
        "haarcascade_frontalface_default.xml",
        "haarcascade_eye.xml",
        "haarcascade_smile.xml",
    )

    for filename in filenames:
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + filename)
        assert not cascade.empty(), filename
