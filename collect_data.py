import argparse
import csv
import time
from pathlib import Path

import cv2

from common import create_landmarker, detect, landmarks_to_features, draw_landmarks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", required=True, help="nama/ID perekam data")
    ap.add_argument("--out", default="data/landmarks.csv")
    ap.add_argument("--target", type=int, default=150, help="sampel per huruf per sesi")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    new_file = not out.exists() or out.stat().st_size == 0
    f = open(out, "a", newline="")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["person", "label"] + [f"f{i}" for i in range(42)])

    cap = cv2.VideoCapture(0)
    landmarker = create_landmarker()
    label, recording, counts = None, False, {}
    t0, last_ts = time.time(), -1

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            ts = max(int((time.time() - t0) * 1000), last_ts + 1)
            last_ts = ts
            result = detect(landmarker, frame, ts)

            feats = None
            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                feats = landmarks_to_features(hand)
                draw_landmarks(frame, hand)

            if recording and label and feats is not None:
                writer.writerow([args.person, label] + feats.tolist())
                counts[label] = counts.get(label, 0) + 1
                if counts[label] >= args.target:
                    recording = False

            status = f"Label: {label} | Rekam: {'ON' if recording else 'OFF'} | {counts.get(label, 0)}/{args.target}"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow("Kumpulkan data", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:            # ESC
                break
            elif key == 32:          # SPASI
                recording = not recording
            elif 97 <= key <= 122:   # a-z
                label = chr(key).upper()
                recording = False
    finally:
        f.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
