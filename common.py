import urllib.request
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = Path("models/hand_landmarker.task")


def ensure_model():
    MODEL_PATH.parent.mkdir(exist_ok=True)
    if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 1_000_000:
        print("Mengunduh model hand_landmarker ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

def create_landmarker():
    ensure_model()
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def detect(landmarker, frame_bgr, timestamp_ms):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return landmarker.detect_for_video(mp_image, int(timestamp_ms))


def landmarks_to_features(hand_landmarks):
    """21 titik (x, y) -> 42 fitur, relatif terhadap pergelangan tangan
    dan diskalakan, agar tidak tergantung posisi/ukuran tangan di layar."""
    pts = np.array([[lm.x, lm.y] for lm in hand_landmarks], dtype=np.float32)
    pts = pts - pts[0]
    scale = float(np.max(np.abs(pts)))
    if scale > 0:
        pts = pts / scale
    return pts.flatten()


def draw_landmarks(frame, hand_landmarks):
    h, w = frame.shape[:2]
    for lm in hand_landmarks:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (0, 255, 0), -1)
