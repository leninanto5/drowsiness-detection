import cv2
import numpy as np
import mediapipe as mp
import winsound
from tensorflow.keras.models import load_model

MODEL_PATH = "model.h5"
IMG_SIZE = 64
CLOSED_FRAME_THRESHOLD = 20  # consecutive "sleepy" frames before alert

mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def get_eye_crop(frame, landmarks, eye_points, w, h):
    xs = [int(landmarks[p].x * w) for p in eye_points]
    ys = [int(landmarks[p].y * h) for p in eye_points]
    x_min, x_max = max(min(xs) - 5, 0), min(max(xs) + 5, w)
    y_min, y_max = max(min(ys) - 5, 0), min(max(ys) + 5, h)
    if x_max <= x_min or y_max <= y_min:
        return None
    return frame[y_min:y_max, x_min:x_max]

def preprocess_eye(eye_img):
    gray = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    normalized = resized / 255.0
    return normalized.reshape(1, IMG_SIZE, IMG_SIZE, 1)

def main():
    model = load_model(MODEL_PATH)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam.")

    closed_frame_count = 0

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            status = "No face detected"

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                eye_crop = get_eye_crop(frame, landmarks, LEFT_EYE, w, h)

                if eye_crop is not None and eye_crop.size > 0:
                    processed = preprocess_eye(eye_crop)
                    prediction = model.predict(processed, verbose=0)[0][0]
                    is_sleepy = prediction > 0.5  # class index 1 = sleepy

                    if is_sleepy:
                        closed_frame_count += 1
                    else:
                        closed_frame_count = 0

                    status = "SLEEPY" if closed_frame_count >= CLOSED_FRAME_THRESHOLD else "Awake"

                    if closed_frame_count >= CLOSED_FRAME_THRESHOLD:
                        winsound.Beep(1000, 300)
                        cv2.putText(frame, "DROWSINESS ALERT!", (50, 100),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            cv2.putText(frame, f"Status: {status}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Drowsiness Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()