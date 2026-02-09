# air_writing.py
import cv2
import numpy as np
import mediapipe as mp


def get_fingers_up(hand_landmarks, handedness_label):
    """
    Returns a list of booleans for [thumb, index, middle, ring, pinky].
    True means the finger is considered "up".
    """
    lm = hand_landmarks.landmark

    fingers = []

    # Thumb: horizontal comparison depends on left/right hand
    if handedness_label == "Right":
        fingers.append(lm[4].x > lm[3].x)
    else:
        fingers.append(lm[4].x < lm[3].x)

    # Other fingers: tip is above PIP joint (smaller y means higher in image)
    fingers.append(lm[8].y < lm[6].y)   # Index
    fingers.append(lm[12].y < lm[10].y) # Middle
    fingers.append(lm[16].y < lm[14].y) # Ring
    fingers.append(lm[20].y < lm[18].y) # Pinky

    return fingers


def main():
    cap = cv2.VideoCapture(0)

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    # Configure MediaPipe Hands
    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6
    )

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

        # Process frame with MediaPipe (expects RGB)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            handedness_label = results.multi_handedness[0].classification[0].label

            # Draw landmarks for visual feedback (optional)
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            fingers = get_fingers_up(hand_landmarks, handedness_label)

            thumb_up, index_up, middle_up, ring_up, pinky_up = fingers

            only_index = index_up and not (thumb_up or middle_up or ring_up or pinky_up)
            index_middle = index_up and middle_up and not (thumb_up or ring_up or pinky_up)
            fist = not any(fingers)

            # Get index finger tip position
            tip = hand_landmarks.landmark[8]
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

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
