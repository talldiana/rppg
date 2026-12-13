import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
import matplotlib.pyplot as plt
import numpy as np

options = vision.FaceLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
)
landmarker = vision.FaceLandmarker.create_from_options(options)

# PART 1: OPENING CAMERA, RECORDING
cap = cv2.VideoCapture(0)          # 1. open the camera

vaartused = []   # values: mean green value of the forehead in each frame
ajad = []        # times: when each value was measured


while True:
    ok, frame = cap.read()         # 2. take a frame -> like picturing with a phone, its saved in memory but nobody can see it yet.
    # frame for computer is just a bunch of nrs (numpy array) where each pixel is 3 nrs.

    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # MediaPipe wants RGB, but OpenCV gives the channels in BGR order
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)  # wrap the frame in a format MediaPipe understands
    result = landmarker.detect_for_video(mp_image, int(time.time() * 1000))  # detect_for_video finds the face


    if result.face_landmarks:                      # face_landmarker.task is a trained neural network
        face = result.face_landmarks[0]            # ~478 points
        h, w = frame.shape[:2]

        ulemine = face[10]      # top of the forehead
        keskmine = face[151]    # middle of the forehead

        # 1. Convert to pixels
        x_kesk = int(ulemine.x * w)   # centre line (x is almost the same for both points)
        y1 = int(ulemine.y * h)       # top edge
        y2 = int(keskmine.y * h)      # bottom edge

        # 2. Width = 2 × height
        korgus = y2 - y1              # height
        laius = 2 * korgus            # width

        # 3. Half of the width to the left of the centre line, half to the right
        x1 = x_kesk - laius // 2
        x2 = x_kesk + laius // 2

        # Take the green channel from the forehead (because hemoglobin absorbs green light)
        otsmik = frame[y1:y2, x1:x2]  # forehead
        roheline = otsmik[:, :, 1]    # green

        # 4. Draw a red rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

        vaartused.append(roheline.mean())
        ajad.append(time.time())

        for p in face:                # draw a green dot on every landmark
            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 1, (0, 255, 0), -1)

        print(face[10].x, face[10].y)


    cv2.imshow("Camera", frame)    # 3. show the frame -> turns nrs back into a picture
   # print(frame.shape) prints the size and how many colour channels each pixel has
   # print(frame[240, 320]) prints the colour code from the middle of the picture (BGR)

    #cv2.rectangle(frame, (p.x * 10), (p.y * 151), (0, 0, 255), 2)

    if cv2.waitKey(1) == ord("q"):          # 4. quit with 'q'
        break

#print(p.x) --> 0.603 means the point is 60% of the way from the left edge of the picture.
#print(p.x * w) --> 0.603 × 640 = 370, so the point is at pixel 370.

cap.release()                      # 4. free the camera
cv2.destroyAllWindows()            # 5. close

ajad = np.array(ajad) - ajad[0]  # time starts from zero

plt.xlabel("Time (s)")
plt.ylabel("Mean of the green channel")
plt.plot(ajad, vaartused)
plt.show()
