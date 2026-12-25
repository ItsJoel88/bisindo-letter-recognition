import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from common import MODEL_PATH, ensure_model, detect, draw_landmarks

parser = argparse.ArgumentParser()
parser.add_argument("--labels", default="TWX")
parser.add_argument("--person", required=True)
parser.add_argument("--samples", type=int, default=300)
args = parser.parse_args()


def features_two(hands):
    """84 fitur: dua tangan diurutkan kiri-kanan layar, satu titik acuan bersama."""
    hands = sorted(hands, key=lambda h: h[0].x)
    pts = np.array([[lm.x, lm.y] for h in hands for lm in h], dtype=np.float32)
    pts -= (pts[0] + pts[21]) / 2
    return (pts / max(float(np.abs(pts).max()), 1e-6)).flatten()


ensure_model()
landmarker = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
)

path = Path("data/landmarks_two.csv")
path.parent.mkdir(exist_ok=True)
new_file = not path.exists()

done = {}
if not new_file:
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["person"] == args.person:
                done[row["label"]] = done.get(row["label"], 0) + 1
todo = [c for c in args.labels.upper() if done.get(c, 0) < args.samples]
if not todo:
    raise SystemExit(f"Data {args.person} sudah lengkap.")

cap = cv2.VideoCapture(0)
t0, last_ts, recording = time.time(), -1, False
index, count = 0, done.get(todo[0], 0)

with path.open("a", newline="") as f:
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["label", "person"] + [f"f{i}" for i in range(84)])
    while index < len(todo):
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        ts = max(int((time.time() - t0) * 1000), last_ts + 1)
        last_ts = ts
        hands = detect(landmarker, frame, ts).hand_landmarks
        for hand in hands:
            draw_landmarks(frame, hand)
        label = todo[index]
        if recording and len(hands) == 2:
            writer.writerow([label, args.person, *features_two(hands)])
            count += 1
        status = "MEREKAM" if recording else "SPASI untuk mulai"
        cv2.putText(frame, f"Huruf {label}: {count}/{args.samples} | {status}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Tangan terdeteksi: {len(hands)} | q: keluar",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Rekam dua tangan", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            recording = not recording
        if count >= args.samples:
            print(f"Selesai {label}: {count} sampel")
            index, recording = index + 1, False
            if index < len(todo):
                count = done.get(todo[index], 0)

cap.release()
landmarker.close()
cv2.destroyAllWindows()