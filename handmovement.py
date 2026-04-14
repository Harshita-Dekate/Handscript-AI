import cv2
import numpy as np
import mediapipe as mp
import math

# ================== SETUP ==================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Canvas
canvas = None

# Drawing settings
color = (42, 42, 165)   # Brown (BGR)
thickness = 3
smoothening = 3

xp, yp = 0, 0
hand_detected = False

# ================== CAMERA ==================
cap = cv2.VideoCapture(0)

# ================== FULLSCREEN ==================
cv2.namedWindow("Air Writing", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Air Writing", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# ================== DISTANCE FUNCTION ==================
def distance(x1, y1, x2, y2):
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

# ================== LOOP ==================
while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    if canvas is None:
        canvas = np.zeros_like(img)

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    hand_detected = False

    # ================== HAND DETECTION ==================
    if results.multi_hand_landmarks:
        hand_detected = True

        for handLms in results.multi_hand_landmarks:
            lm_list = []

            for id, lm in enumerate(handLms.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((cx, cy))

            # Index & middle finger
            x1, y1 = lm_list[8]
            x2, y2 = lm_list[12]

            # ================== DRAW MODE ==================
            if y1 < y2:  # index finger up
                cv2.circle(img, (x1, y1), 6, color, cv2.FILLED)

                if xp == 0 and yp == 0:
                    xp, yp = x1, y1

                # Only draw if movement is enough (smooth writing)
                if distance(xp, yp, x1, y1) > 2:

                    # smoothing effect
                    x1 = xp + (x1 - xp) // smoothening
                    y1 = yp + (y1 - yp) // smoothening

                    cv2.line(canvas, (xp, yp), (x1, y1), color, thickness)

                    xp, yp = x1, y1
            else:
                xp, yp = 0, 0

            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

    # ================== STOP IF HAND LOST ==================
    if not hand_detected:
        xp, yp = 0, 0

    # ================== MERGE CANVAS ==================
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)

    img = cv2.bitwise_and(img, inv)
    img = cv2.bitwise_or(img, canvas)

    # ================== DISPLAY ==================
    cv2.imshow("Air Writing", img)

    key = cv2.waitKey(1)

    # CLEAR
    if key == ord('c'):
        canvas = np.zeros_like(img)

    # EXIT
    if key == 27:
        break

# ================== CLEANUP ==================
cap.release()
cv2.destroyAllWindows()