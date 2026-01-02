import cv2
import time
import numpy as np
import math
import mediapipe as mp
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# --- Configuration ---
wCam, hCam = 640, 480 

# *** SENSITIVITY SETTINGS ***
# Lower this number to make it MORE sensitive (easier to reach 100%)
# Increase this number if it reaches 100% too early.
max_hand_distance = 200  # Was 300 previously. Try 150-200.
min_hand_distance = 30   # Distance for 0% volume.

# --- Camera Setup ---
cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

# --- MediaPipe Hand Setup ---
mpHands = mp.solutions.hands
hands = mpHands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mpDraw = mp.solutions.drawing_utils

# --- Pycaw Volume Setup (Fixed for version compatibility) ---
devices = AudioUtilities.GetSpeakers()
interface = None
try:
    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
except AttributeError:
    interface = devices._dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)

volume = cast(interface, POINTER(IAudioEndpointVolume))
volRange = volume.GetVolumeRange()
minVol = volRange[0]
maxVol = volRange[1]

vol = 0
volBar = 400
volPer = 0

# --- Main Loop ---
pTime = 0 

print(f"System initialized. Max distance set to {max_hand_distance}. Press 'q' to exit.")

while True:
    success, img = cap.read()
    if not success:
        print("Failed to access camera")
        break

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    lmList = []
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            for id, lm in enumerate(handLms.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy])
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

    if len(lmList) != 0:
        # 4 = Thumb Tip, 8 = Index Tip
        x1, y1 = lmList[4][1], lmList[4][2]
        x2, y2 = lmList[8][1], lmList[8][2]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
        cv2.circle(img, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
        cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
        cv2.circle(img, (cx, cy), 10, (255, 0, 255), cv2.FILLED)

        length = math.hypot(x2 - x1, y2 - y1)

        # *** NEW SENSITIVITY MAPPING ***
        # Maps the measured length to the volume range using the new variable
        vol = np.interp(length, [min_hand_distance, max_hand_distance], [minVol, maxVol])
        volBar = np.interp(length, [min_hand_distance, max_hand_distance], [400, 150])
        volPer = np.interp(length, [min_hand_distance, max_hand_distance], [0, 100])

        volume.SetMasterVolumeLevel(vol, None)

        if length < min_hand_distance:
            cv2.circle(img, (cx, cy), 10, (0, 255, 0), cv2.FILLED)

    # Draw Volume Bar
    cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 3)
    cv2.rectangle(img, (50, int(volBar)), (85, 400), (0, 255, 0), cv2.FILLED)
    cv2.putText(img, f'{int(volPer)} %', (40, 450), cv2.FONT_HERSHEY_COMPLEX,
                1, (0, 250, 0), 3)

    # Calculate and Display FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (40, 50), cv2.FONT_HERSHEY_COMPLEX,
                1, (255, 0, 0), 3)

    cv2.imshow("Gesture Volume Control", img)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()