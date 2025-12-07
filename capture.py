import cv2
import os

def capture_faces(name):
    if name.strip() == "":
        print("Name is empty!")
        return

    folder = f"dataset/{name}"
    os.makedirs(folder, exist_ok=True)

    # Try to open camera (with CAP_DSHOW for Windows)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Could not open camera on index 0.")
        cap.release()
        cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

        if not cap.isOpened():
            print("Could not open camera on index 1 either.")
            print("Check if another app is using the camera (Zoom, browser, Camera app, etc.)")
            return

    print("Camera opened. Press 'c' to capture, 'q' to quit.")
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera.")
            break

        cv2.imshow("Capture Faces - Press 'c' to save photo, 'q' to quit", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('c'):
            count += 1
            cv2.imwrite(f"{folder}/{count}.jpg", frame)
            print("Captured", count)

        if count == 20:
            print("Collected 20 images, closing.")
            break

        if key == ord('q'):
            print("Quit pressed, closing.")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    capture_faces("TestUser")
