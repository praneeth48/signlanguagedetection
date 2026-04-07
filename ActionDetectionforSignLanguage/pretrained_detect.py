"""Real-time sign language detection using a pretrained MediaPipe Gesture Recognizer.

No training required — uses Google's pretrained model that recognizes:
  Closed_Fist, Open_Palm, Pointing_Up, Thumb_Down, Thumb_Up, Victory, ILoveYou

These are mapped to sign language labels where possible.
"""

import os
import time
import threading
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "gesture_recognizer.task")

# Map pretrained gesture names → sign language labels.
# Adjust these mappings based on which gestures best match your signs.
GESTURE_MAP = {
    "Open_Palm":   "hello",
    "Thumb_Up":    "thanks",
    "Closed_Fist": "sorry",
    "ILoveYou":    "thanks",
    "Pointing_Up": "hello",
    "Victory":     "thanks",
    "Thumb_Down":  "sorry",
    "None":        "idle",
}

COLORS = {
    "hello":  (0, 255, 0),
    "thanks": (255, 200, 0),
    "sorry":  (0, 100, 255),
    "idle":   (180, 180, 180),
}

HAND_CONNECTIONS = frozenset([
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
])


class GestureDetector:
    def __init__(self, model_path=MODEL_PATH):
        self._result = None
        self._result_lock = threading.Lock()

        options = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            result_callback=self._on_result,
        )
        self.recognizer = vision.GestureRecognizer.create_from_options(options)

    def _on_result(self, result, output_image, timestamp_ms):
        with self._result_lock:
            self._result = result

    def process_frame(self, frame_rgb, timestamp_ms):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        self.recognizer.recognize_async(mp_image, timestamp_ms)

    def get_latest_result(self):
        with self._result_lock:
            return self._result

    def close(self):
        self.recognizer.close()


def draw_hand_landmarks(image, result):
    """Draw hand landmarks from the gesture recognizer result."""
    if not result or not result.hand_landmarks:
        return
    for hand_landmarks in result.hand_landmarks:
        h, w, _ = image.shape
        for lm in hand_landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(image, (cx, cy), 3, (245, 117, 66), -1)
        for conn in HAND_CONNECTIONS:
            start = hand_landmarks[conn[0]]
            end = hand_landmarks[conn[1]]
            cv2.line(image,
                     (int(start.x * w), int(start.y * h)),
                     (int(end.x * w), int(end.y * h)),
                     (245, 66, 230), 2)


def parse_gestures(result):
    """Extract gesture labels and confidences from the recognizer result."""
    if not result or not result.gestures:
        return []

    detections = []
    for i, gesture_list in enumerate(result.gestures):
        if not gesture_list:
            continue
        top_gesture = gesture_list[0]
        raw_name = top_gesture.category_name
        confidence = top_gesture.score
        mapped = GESTURE_MAP.get(raw_name, "idle")

        handedness = "Unknown"
        if result.handedness and i < len(result.handedness):
            handedness = result.handedness[i][0].category_name

        detections.append({
            "raw_gesture": raw_name,
            "sign": mapped,
            "confidence": confidence,
            "hand": handedness,
        })
    return detections


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Pretrained model not found at {MODEL_PATH}")
        print("Download it with:")
        print("  curl -L -o gesture_recognizer.task \\")
        print("    https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task")
        return

    detector = GestureDetector(MODEL_PATH)
    print("Pretrained gesture recognizer loaded!")

    sentence = []
    last_added_time = 0
    word_cooldown = 1.5
    last_sign = "idle"

    predictions = []
    stable_frames = 8
    min_same = 4

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("Camera not opened")
        return

    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp_ms = int(time.time() * 1000)
            detector.process_frame(frame_rgb, timestamp_ms)

            result = detector.get_latest_result()

            draw_hand_landmarks(frame, result)

            detections = parse_gestures(result)

            current_sign = "idle"
            current_conf = 0.0
            for det in detections:
                if det["sign"] != "idle" and det["confidence"] > current_conf:
                    current_sign = det["sign"]
                    current_conf = det["confidence"]

            if current_sign != "idle":
                last_sign = current_sign

            predictions.append(current_sign)
            predictions = predictions[-stable_frames:]

            current_time = time.time()
            most_common = max(set(predictions), key=predictions.count)

            if (
                most_common != "idle"
                and predictions.count(most_common) >= min_same
                and current_conf > 0.5
            ):
                if current_time - last_added_time > word_cooldown:
                    if len(sentence) == 0 or most_common != sentence[-1]:
                        sentence.append(most_common)
                        last_added_time = current_time

                last_sign = most_common
                sentence = sentence[-20:]

            # Draw detection info
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), (0, 0, 0), -1)

            sentence_text = "Sentence: " + " ".join(sentence)
            cv2.putText(frame, sentence_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

            status = f"Current: {last_sign}"
            if detections:
                det_strs = [f"{d['raw_gesture']}({d['confidence']:.0%})->{d['sign']}" for d in detections]
                status += "  |  Raw: " + ", ".join(det_strs)

            color = COLORS.get(last_sign, (255, 255, 255))
            cv2.putText(frame, status, (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

            cv2.imshow("Sign Language Detection (Pretrained)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                sentence = []

            frame_count += 1

    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
