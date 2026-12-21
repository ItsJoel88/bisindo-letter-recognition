import time
import cv2
from common import create_landmarker, detect, draw_landmarks

cap = cv2.VideoCapture(0)
landmarker = create_landmarker()
t0, last_ts = time.time(), -1

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    ts = max(int((time.time() - t0) * 1000), last_ts + 1)
    last_ts = ts
    result = detect(landmarker, frame, ts)
    if result.hand_landmarks:
        draw_landmarks(frame, result.hand_landmarks[0])
    cv2.imshow("Tes tangan", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()