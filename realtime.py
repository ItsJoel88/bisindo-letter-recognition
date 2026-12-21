import time
from collections import Counter, deque

import cv2
import joblib

from common import create_landmarker, detect, landmarks_to_features, draw_landmarks

CONF_THRESHOLD = 0.6
BUFFER_SIZE = 12

model = joblib.load("models/sign_model.joblib")
landmarker = create_landmarker()
cap = cv2.VideoCapture(0)
buffer = deque(maxlen=BUFFER_SIZE)
t0, last_ts = time.time(), -1

while True:
    ok, frame = cap.read()
    if not ok:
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

    shown = Counter(buffer).most_common(1)[0][0] if buffer else None
    text = shown if shown not in (None, "?") else "-"
    cv2.putText(frame, f"Huruf: {text}  ({conf:.2f})", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)
    cv2.imshow("Deteksi bahasa isyarat", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
