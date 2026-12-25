import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib

from common import create_landmarker, detect, landmarks_to_features, draw_landmarks

CONF_THRESHOLD = 0.9
BUFFER_SIZE = 12
HOLD_SECONDS = 0.4  # lama huruf harus stabil sebelum masuk ke kata
MODEL_FILE = Path("models/sign_model.joblib")
WINDOW = "Pengenal Huruf BISINDO"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put(frame, text, pos, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(frame, text, pos, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(frame, text, pos, FONT, scale, color, thick, cv2.LINE_AA)


if not MODEL_FILE.exists():
    sys.exit(f"Model tidak ditemukan: {MODEL_FILE}. Jalankan train.py dulu.")
model = joblib.load(MODEL_FILE)
letters = " ".join(model.classes_)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    sys.exit("Kamera tidak bisa dibuka. Cek izin kamera atau tutup aplikasi lain.")
landmarker = create_landmarker()

buffer = deque(maxlen=BUFFER_SIZE)
t0, last_ts = time.time(), -1
word = ""
candidate, since, added = None, 0.0, False

while True:
    ok, frame = cap.read()
    if not ok:
        print("Gagal membaca frame dari kamera.")
        break
    frame = cv2.flip(frame, 1)

    ts = max(int((time.time() - t0) * 1000), last_ts + 1)
    last_ts = ts
    result = detect(landmarker, frame, ts)

    conf = 0.0
    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        draw_landmarks(frame, hand)
        feats = landmarks_to_features(hand)
        proba = model.predict_proba([feats])[0]
        i = proba.argmax()
        conf = float(proba[i])
        buffer.append(model.classes_[i] if conf >= CONF_THRESHOLD else "?")
    else:
        buffer.append(None)

    shown = Counter(buffer).most_common(1)[0][0]

    now = time.time()
    if shown != candidate:
        candidate, since, added = shown, now, False
    elif shown not in (None, "?") and not added and now - since >= HOLD_SECONDS:
        word += str(shown)
        added = True

    h, w = frame.shape[:2]
    if shown is None:
        put(frame, "Tangan tidak terdeteksi", (20, 50), 1.0, (0, 200, 255))
    elif shown == "?":
        put(frame, "Belum yakin", (20, 50), 1.0, (0, 200, 255))
    else:
        label = f"{shown}  {conf:.0%}" if result.hand_landmarks else str(shown)
        put(frame, label, (20, 50), 1.2, (0, 255, 0), 3)

    if word:
        text = word[-16:]
        (tw, _), _ = cv2.getTextSize(text, FONT, 2.0, 5)
        put(frame, text, ((w - tw) // 2, h - 80), 2.0, (255, 255, 255), 5)

    put(frame, f"Tangan kanan: {letters}", (20, h - 40), 0.6)
    put(frame, "Backspace: hapus | C: kosongkan | Q/ESC: keluar", (20, h - 15), 0.6)
    cv2.imshow(WINDOW, frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q")):
        break
    if key in (8, 127):  # Backspace (127 di macOS)
        word = word[:-1]
    elif key == ord("c"):
        word = ""

cap.release()
landmarker.close()
cv2.destroyAllWindows()