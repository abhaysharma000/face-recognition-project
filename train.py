import cv2
import os
import numpy as np

def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = []
    labels = []
    label_map = {}
    label_id = 0

    DATASET_DIR = "dataset"

    for name in os.listdir(DATASET_DIR):
        folder = os.path.join(DATASET_DIR, name)
        if not os.path.isdir(folder):
            continue

        label_map[label_id] = name  # store mapping

        for img_name in os.listdir(folder):
            img_path = os.path.join(folder, img_name)
            img = cv2.imread(img_path)

            if img is None:
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            face = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in face:
                roi = gray[y:y+h, x:x+w]
                faces.append(roi)
                labels.append(label_id)
                break

        label_id += 1

    if len(faces) == 0:
        print("No faces found in dataset. Train aborted.")
        return

    print("Training...")
    recognizer.train(faces, np.array(labels))
    recognizer.save("model.yml")
    np.save("labels.npy", label_map)

    print("Training Complete!")
    print("Model saved as model.yml")
    print("Labels saved as labels.npy")

if __name__ == "__main__":
    train_model()
