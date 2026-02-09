# air_writing.py
import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return True

    os.makedirs(MODEL_DIR, exist_ok=True)
    try:
        print("Downloading hand landmarker model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model saved to:", MODEL_PATH)
        return True
    except Exception as exc:
        print("Error: could not download model.")
        print(exc)
        print("Download it manually and place it at:", MODEL_PATH)
        print("Model URL:", MODEL_URL)
        return False


def create_landmarker():
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.6,
    )
    return vision.HandLandmarker.create_from_options(options)


def get_fingers_up(landmarks, handedness_label):
    """
    Returns a list of booleans for [thumb, index, middle, ring, pinky].
    True means the finger is considered "up".
    """
    # Thumb: horizontal comparison depends on left/right hand
    if handedness_label == "Right":
        thumb_up = landmarks[4].x > landmarks[3].x
    else:
        thumb_up = landmarks[4].x < landmarks[3].x

    # Other fingers: tip is above PIP joint (smaller y means higher in image)
    index_up = landmarks[8].y < landmarks[6].y
    middle_up = landmarks[12].y < landmarks[10].y
    ring_up = landmarks[16].y < landmarks[14].y
    pinky_up = landmarks[20].y < landmarks[18].y

    return [thumb_up, index_up, middle_up, ring_up, pinky_up]


def main():
    if not ensure_model():
        return

    landmarker = create_landmarker()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        print("If you have multiple cameras, try VideoCapture(1).")
        landmarker.close()
        return

    canvas = None
    prev_point = None
    draw_color = (255, 255, 255)  # White drawing on black canvas
    thickness = 5

    while True:
        success, frame = cap.read()
        if not success:
            break

        # Mirror the image for natural interaction
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        if canvas is None:
            canvas = np.zeros_like(frame)

        # Process frame with MediaPipe Tasks (expects RGB)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(time.monotonic() * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            if result.handedness and result.handedness[0]:
                handedness_label = result.handedness[0][0].category_name
            else:
                handedness_label = "Right"

            fingers = get_fingers_up(landmarks, handedness_label)

            thumb_up, index_up, middle_up, ring_up, pinky_up = fingers

            only_index = index_up and not (thumb_up or middle_up or ring_up or pinky_up)
            index_middle = index_up and middle_up and not (thumb_up or ring_up or pinky_up)
            fist = not any(fingers)

            # Get index finger tip position
            tip = landmarks[8]
            current_point = (int(tip.x * w), int(tip.y * h))

            if fist:
                # Clear the canvas
                canvas = np.zeros_like(frame)
                prev_point = None
            elif only_index:
                # Draw on canvas
                if prev_point is not None:
                    cv2.line(canvas, prev_point, current_point, draw_color, thickness)
                prev_point = current_point
            elif index_middle:
                # Stop drawing (pen up)
                prev_point = None
            else:
                # Any other gesture: do not draw
                prev_point = None

            # Small circle to show the index tip
            cv2.circle(frame, current_point, 5, (0, 255, 0), -1)
        else:
            prev_point = None

        # Overlay the drawing canvas on the live feed
        output = cv2.addWeighted(frame, 1.0, canvas, 1.0, 0)

        cv2.imshow("Air Writing", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
