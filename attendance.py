import cv2
import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta

# Files created by train.py
MODEL_FILE = "model.yml"
LABELS_FILE = "labels.npy"
CSV_FILE = "attendance.csv"

# Recognition settings
CONFIDENCE_THRESHOLD = 70   # lower -> stricter match (tune 50-90)
COOLDOWN_MINUTES = 5        # don't re-mark same person within this many minutes

# face detector (safe to create at import time)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# bookkeeping to avoid duplicate marking
last_seen = {}  # name -> datetime of last mark


def mark_attendance(name):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = pd.DataFrame([[name, now]], columns=["Name", "Time"])
    if not os.path.exists(CSV_FILE):
        row.to_csv(CSV_FILE, index=False)
    else:
        row.to_csv(CSV_FILE, mode="a", header=False, index=False)
    print(f"[{now}] Marked: {name}")


def can_mark(name):
    """Return True if enough time passed since last mark for this name."""
    if name not in last_seen:
        return True
    return datetime.now() - last_seen[name] > timedelta(minutes=COOLDOWN_MINUTES)


def main():
    # 🔹 NEW: check if model files exist
    if not os.path.exists(MODEL_FILE) or not os.path.exists(LABELS_FILE):
        print("Model or labels not found. Please train the model first.")
        return

    # 🔹 NEW: load recognizer and labels INSIDE main()
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)
    label_map = np.load(LABELS_FILE, allow_pickle=True).item()  # {id: name}

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    print("Starting attendance. Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
            )

            for (x, y, w, h) in faces:
                face_roi = gray[y:y + h, x:x + w]
                try:
                    face_resized = cv2.resize(face_roi, (200, 200))
                except Exception:
                    face_resized = face_roi

                label_id, confidence = recognizer.predict(face_resized)

                # LBPH: lower confidence = better match
                if confidence < CONFIDENCE_THRESHOLD:
                    name = label_map.get(label_id, "Unknown")
                else:
                    name = "Unknown"

                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame,
                    f"{name} {int(confidence)}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2,
                )

                if name != "Unknown" and can_mark(name):
                    mark_attendance(name)
                    last_seen[name] = datetime.now()

            cv2.imshow("Attendance", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Stopped")


if __name__ == "__main__":
    main()
