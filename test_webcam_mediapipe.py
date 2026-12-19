"""Temporary webcam and MediaPipe Hands verification test."""

import sys
import cv2
import mediapipe as mp


WINDOW_NAME = "ASL Medical Translator - Webcam & MediaPipe Hands Test"


def open_camera(index: int) -> cv2.VideoCapture | None:
    """Attempt to open a webcam at the given index and read a test frame."""
    for backend in (cv2.CAP_ANY, cv2.CAP_DSHOW):
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                return cap
        cap.release()
    return None


def main() -> int:
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    cap = None
    opened_index = None

    for idx in (0, 1):
        cap = open_camera(idx)
        if cap is not None:
            opened_index = idx
            break
        print(f"Camera index {idx} failed to open or read a frame.")

    if cap is None:
        print("ERROR: Could not open webcam at index 0 or index 1.")
        return 1

    print(f"CAMERA_OPENED: True (index={opened_index})")

    frames_displayed = 0
    frames_with_hands = 0
    max_hands_detected = 0
    exit_reason = "unknown"

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                exit_reason = "frame_read_failed"
                print("ERROR: Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            results = hands.process(rgb_frame)
            rgb_frame.flags.writeable = True

            num_hands = (
                len(results.multi_hand_landmarks)
                if results.multi_hand_landmarks
                else 0
            )

            if num_hands > 0:
                frames_with_hands += 1
                if num_hands > max_hands_detected:
                    max_hands_detected = num_hands
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )

            cv2.putText(
                frame,
                f"Hands detected: {num_hands}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "Press Q to close",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(WINDOW_NAME, frame)
            frames_displayed += 1

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                exit_reason = "user_pressed_q"
                break

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                exit_reason = "window_closed"
                break
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()

    print(f"FRAMES_DISPLAYED: {frames_displayed}")
    print(f"FRAMES_WITH_HANDS: {frames_with_hands}")
    print(f"MAX_HANDS_DETECTED: {max_hands_detected}")
    print(f"EXIT_REASON: {exit_reason}")
    return 0 if frames_displayed > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
