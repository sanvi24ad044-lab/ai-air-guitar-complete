import csv
import os
import cv2
import mediapipe as mp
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

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.75)

if not os.path.exists(CSV_PATH):
    header = ['label'] + [f'{axis}{i}' for i in range(21) for axis in ('x', 'y', 'z')]
    with open(CSV_PATH, 'w', newline='') as f:
        csv.writer(f).writerow(header)

def normalize_landmarks(landmarks):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    wrist = coords[0].copy()
    coords -= wrist  # Translation invariance
    scale = np.max(np.linalg.norm(coords, axis=1)) + 1e-6
    coords /= scale  # Scale invariance
    return coords.flatten().tolist()

cap = cv2.VideoCapture(0)
counts = {v: 0 for v in CHORD_MAP.values()}

print("Hold chord sign and press 0-5 to record samples. Press Q to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

    if result.multi_hand_landmarks:
        hand_lms = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

        if key in CHORD_MAP:
            label = CHORD_MAP[key]
            features = normalize_landmarks(hand_lms.landmark)
            with open(CSV_PATH, 'a', newline='') as f:
                csv.writer(f).writerow([label] + features)
            counts[label] += 1

    y_pos = 30
    for k, v in CHORD_MAP.items():
        cv2.putText(frame, f"[{chr(k)}] {v}: {counts[v]}", (15, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 200), 2)
        y_pos += 28

    cv2.imshow('Air Guitar - Dataset Collector', frame)

cap.release()
cv2.destroyAllWindows()
