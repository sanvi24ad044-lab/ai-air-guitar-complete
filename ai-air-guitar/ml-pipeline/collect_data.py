import csv
import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

CHORD_MAP = {
    ord('0'): 'MUTE',
    ord('1'): 'E_MIN',
    ord('2'): 'A_MIN',
    ord('3'): 'G_MAJ',
    ord('4'): 'C_MAJ',
    ord('5'): 'F_MAJ',
}

CSV_PATH = 'chord_landmarks.csv'
MODEL_PATH = 'hand_landmarker.task'
SAMPLES_PER_BURST = 120

if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        MODEL_PATH
    )

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.6
)
detector = vision.HandLandmarker.create_from_options(options)

if not os.path.exists(CSV_PATH):
    header = ['label'] + [f'{axis}{i}' for i in range(21) for axis in ('x', 'y', 'z')]
    with open(CSV_PATH, 'w', newline='') as f:
        csv.writer(f).writerow(header)

def normalize_landmarks(landmarks):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    wrist = coords[0].copy()
    coords -= wrist
    scale = np.max(np.linalg.norm(coords, axis=1)) + 1e-6
    coords /= scale
    return coords.flatten().tolist()

# Auto-detect working non-black Windows webcam
cap = None
for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
    for idx in [0, 1, 2]:
        test_cap = cv2.VideoCapture(idx, backend)
        if test_cap.isOpened():
            for _ in range(5):
                ret, test_frame = test_cap.read()
            if ret and test_frame is not None and test_frame.mean() > 5:
                cap = test_cap
                print(f"Connected to camera index {idx} (backend {backend})")
                break
        test_cap.release()
    if cap is not None:
        break

if cap is None:
    print("ERROR: No active camera feed found. Check Windows Settings > Privacy & Security > Camera.")
    exit(1)

counts = {v: 0 for v in CHORD_MAP.values()}
active_label = None
remaining_burst = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key in CHORD_MAP:
        active_label = CHORD_MAP[key]
        remaining_burst = SAMPLES_PER_BURST

    hand_detected = bool(result.hand_landmarks)

    if hand_detected:
        hand_lms = result.hand_landmarks[0]
        for lm in hand_lms:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 6, (0, 255, 200), -1)

        if active_label and remaining_burst > 0:
            features = normalize_landmarks(hand_lms)
            with open(CSV_PATH, 'a', newline='') as f:
                csv.writer(f).writerow([active_label] + features)
            counts[active_label] += 1
            remaining_burst -= 1

    # Status Banner
    status_text = (
        f"RECORDING {active_label} ({remaining_burst} left)..."
        if remaining_burst > 0
        else "Press 0-5 ONCE to auto-record 120 samples | Q to finish"
    )
    cv2.putText(frame, status_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)

    hand_msg = "HAND DETECTED" if hand_detected else "NO HAND IN FRAME - Show Left Hand!"
    hand_color = (0, 255, 0) if hand_detected else (0, 0, 255)
    cv2.putText(frame, hand_msg, (15, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, hand_color, 2)

    y_pos = 98
    for k, v in CHORD_MAP.items():
        cv2.putText(frame, f"[{chr(k)}] {v}: {counts[v]}", (15, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_pos += 26

    cv2.imshow('Air Guitar - Auto Dataset Collector', frame)

cap.release()
cv2.destroyAllWindows()
print("Saved counts:", counts)