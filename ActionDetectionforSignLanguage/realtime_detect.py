import os
import json
import time
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

actions = np.array(["hello", "thanks", "sorry", "idle"])

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results


def draw_styled_landmarks(image, results):
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(80, 22, 10), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=2)
        )
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2)
        )
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
        )


def extract_keypoints(results):
    """Pose (33*4=132) + left hand (21*3=63) + right hand (21*3=63) = 258 features.

    Must match collect_data.py and train_model.py exactly.
    """
    pose = np.array([[res.x, res.y, res.z, res.visibility]
                     for res in results.pose_landmarks.landmark]).flatten() \
        if results.pose_landmarks else np.zeros(33 * 4)

    lh = np.array([[res.x, res.y, res.z]
                   for res in results.left_hand_landmarks.landmark]).flatten() \
        if results.left_hand_landmarks else np.zeros(21 * 3)

    rh = np.array([[res.x, res.y, res.z]
                   for res in results.right_hand_landmarks.landmark]).flatten() \
        if results.right_hand_landmarks else np.zeros(21 * 3)

    return np.concatenate([pose, lh, rh])


def load_scaler(path):
    """Load the mean/std scaler saved during training."""
    with open(path) as f:
        data = json.load(f)
    return np.array(data["mean"]), np.array(data["std"])


def main():
    model_path = os.path.join(SCRIPT_DIR, "..", "action.h5")
    scaler_path = os.path.join(SCRIPT_DIR, "..", "scaler.json")

    if not os.path.exists(model_path):
        print(f"ERROR: action.h5 not found at {model_path}")
        return

    model = load_model(model_path)
    print("Model loaded successfully!")

    expected_keypoints = model.input_shape[2]
    print(f"Model expects {expected_keypoints} keypoints per frame")

    scaler_mean, scaler_std = None, None
    if os.path.exists(scaler_path):
        scaler_mean, scaler_std = load_scaler(scaler_path)
        print("Scaler loaded - normalization enabled")
    else:
        print("WARNING: scaler.json not found, running without normalization")

    sequence = []
    sentence = []

    last_added_time = 0
    word_cooldown = 1.5

    predictions = []
    last_action = "idle"

    threshold = 0.7
    stable_frames = 10
    min_same = 6

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("Camera not opened")
        return

    with mp_holistic.Holistic(
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as holistic:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera frame not received")
                continue

            image, results = mediapipe_detection(frame, holistic)
            draw_styled_landmarks(image, results)

            keypoints = extract_keypoints(results)

            if keypoints.shape[0] != expected_keypoints:
                print(f"ERROR: keypoints shape {keypoints.shape[0]} != expected {expected_keypoints}")
                continue

            sequence.append(keypoints)
            sequence = sequence[-30:]

            if len(sequence) == 30:
                batch = np.array(sequence, dtype=np.float32)

                if scaler_mean is not None:
                    batch = (batch - scaler_mean) / scaler_std

                batch = np.expand_dims(batch, axis=0)

                res = model.predict(batch, verbose=0)[0]

                confidence = float(np.max(res))
                idx = int(np.argmax(res))
                predicted_action = actions[idx]
                last_action = predicted_action

                predictions.append(predicted_action)
                predictions = predictions[-stable_frames:]

                current_time = time.time()

                if (
                    confidence > threshold
                    and predictions.count(predicted_action) >= min_same
                    and predicted_action != "idle"
                    and (results.left_hand_landmarks or results.right_hand_landmarks)
                ):
                    if current_time - last_added_time > word_cooldown:
                        if len(sentence) == 0 or predicted_action != sentence[-1]:
                            sentence.append(predicted_action)
                            last_added_time = current_time

                    last_action = predicted_action
                    sentence = sentence[-20:]

            cv2.rectangle(image, (0, 0), (image.shape[1], 60), (0, 0, 0), -1)

            text = "Sentence: " + " ".join(sentence) + " | Current: " + last_action

            cv2.putText(
                image, text, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA
            )

            cv2.imshow("Sign Language Detection", image)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord("c"):
                sentence = []

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
