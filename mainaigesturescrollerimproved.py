import cv2, time, pyautogui
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Configurations
BASE_SCROLL_SPEED = 300   # Base multiplier for scroll speed
SCROLL_DELAY = 1          # Seconds between scroll actions
CAM_WIDTH, CAM_HEIGHT = 640, 480

def detect_gesture(landmarks, handedness):
    """Detect open palm (scroll up) or closed fist (scroll down)."""
    fingers = []
    tips = [mp_hands.HandLandmark.INDEX_FINGER_TIP, mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
            mp_hands.HandLandmark.RING_FINGER_TIP, mp_hands.HandLandmark.PINKY_TIP]

    # Check fingers (except thumb)
    for tip in tips:
        if landmarks.landmark[tip].y < landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    # Check thumb
    thumb_tip = landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip = landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]
    if (handedness == "Right" and thumb_tip.x > thumb_ip.x) or (handedness == "Left" and thumb_tip.x < thumb_ip.x):
        fingers.append(1)
    else:
        fingers.append(0)

    if sum(fingers) == 5:
        return "scroll_up"
    elif sum(fingers) == 0:
        return "scroll_down"
    else:
        return "none"

def calculate_scroll_speed(landmarks, w, h):
    """Use thumb–index distance to adjust scroll speed dynamically."""
    thumb = landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    index = landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    x1, y1 = int(thumb.x * w), int(thumb.y * h)
    x2, y2 = int(index.x * w), int(index.y * h)
    distance = math.hypot(x2 - x1, y2 - y1)
    return int(BASE_SCROLL_SPEED * (distance / 50))  # normalize distance

cap = cv2.VideoCapture(0)
cap.set(3, CAM_WIDTH)
cap.set(4, CAM_HEIGHT)
last_scroll = p_time = 0

print("Gesture Scroll Control Active\nOpen palm: Scroll Up\nFist: Scroll Down\nPress 'q' to exit")

while cap.isOpened():
    success, img = cap.read()
    if not success: break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    gesture, handedness = "none", "Unknown"

    if results.multi_hand_landmarks:
        for hand, handedness_info in zip(results.multi_hand_landmarks, results.multi_handedness):
            handedness = handedness_info.classification[0].label
            gesture = detect_gesture(hand, handedness)
            mp_drawing.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)

            # Bounding box for visualization
            x_min = min([lm.x for lm in hand.landmark]) * w
            y_min = min([lm.y for lm in hand.landmark]) * h
            x_max = max([lm.x for lm in hand.landmark]) * w
            y_max = max([lm.y for lm in hand.landmark]) * h
            cv2.rectangle(img, (int(x_min), int(y_min)), (int(x_max), int(y_max)), (0, 255, 0), 2)

            # Scroll effect with delay
            if (time.time() - last_scroll) > SCROLL_DELAY:
                scroll_speed = calculate_scroll_speed(hand, w, h)
                if gesture == "scroll_up":
                    pyautogui.scroll(scroll_speed)
                elif gesture == "scroll_down":
                    pyautogui.scroll(-scroll_speed)
                last_scroll = time.time()

    # FPS calculation
    fps = 1 / (time.time() - p_time) if (time.time() - p_time) > 0 else 0
    p_time = time.time()

    # Display info
    cv2.putText(img, f"FPS: {int(fps)} | Hand: {handedness} | Gesture: {gesture}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imshow("Gesture Control", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
