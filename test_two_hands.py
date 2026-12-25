import time

import cv2
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from common import MODEL_PATH, ensure_model, detect, draw_landmarks

ensure_model()
landmarker = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
)

cap = cv2.VideoCapture(0)
t0, last_ts = time.time(), -1
total = two = 0

print("Bentuk satu huruf, tahan sekitar 10 detik, lalu tekan q.")
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    ts = max(int((time.time() - t0) * 1000), last_ts + 1)
    last_ts = ts
    hands = detect(landmarker, frame, ts).hand_landmarks
    for hand in hands:
        draw_landmarks(frame, hand)

    # 3 detik pertama untuk bersiap, belum dihitung
    counting = time.time() - t0 > 3
    if counting:
        total += 1
        two += len(hands) == 2
    status = "MENGHITUNG" if counting else "BERSIAP"
    cv2.putText(frame, f"{status} | tangan: {len(hands)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Tes dua tangan", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
landmarker.close()
cv2.destroyAllWindows()
if total:
    print(f"Dua tangan terdeteksi pada {two / total:.0%} dari {total} frame.")