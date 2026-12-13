# rPPG: measuring pulse from a webcam

>  Work still in progress. The program finds the face and records the colour signal from the forehead. Next step: turning that signal into a heart rate.

**Remote photoplethysmography (rPPG)** measures your pulse with an ordinary camera, without touching the skin. I have a background in physiotherapy, and this project is where my medical knowledge meets programming.

## The physiology behind it

With every heartbeat, a small wave of blood reaches the capillaries in the skin. Hemoglobin in red blood cells absorbs green light strongly, so when there is more blood in the skin, slightly less green light is reflected back. The change is far too small to see with the eye, but a camera can measure it. Averaged over a patch of skin, the green value rises and falls in rhythm with the heart.

The forehead is a good place to measure: it has many capillaries, little hair, and it moves less than the mouth or cheeks.

## How it works

1. **Camera:** OpenCV reads frames from the webcam.
2. **Face tracking:** MediaPipe Face Landmarker finds 478 points on the face in every frame.
3. **Region of interest:** two landmarks on the forehead define a rectangle that follows the head as it moves.
4. **Signal:** the mean green value inside the rectangle is stored for every frame, with a timestamp.
5. **Plot:** after quitting (`q`), matplotlib plots the green signal over time.

## Status / to do

- [x] Webcam capture and face landmark tracking
- [x] Forehead region that follows the face
- [x] Green channel signal over time
- [ ] Filter the signal to the heart rate range (about 0.7 to 3 Hz, i.e. 42 to 180 bpm)
- [ ] Find the heart rate from the signal (FFT / peak detection)
- [ ] Compare with ground truth from a public research dataset (UBFC-rPPG)
- [ ] Show the live heart rate on screen

## Run it

```sh
pip install -r requirements.txt
python main.py
```

Press `q` to stop recording and see the plot. `face_landmarker.task` is Google's MediaPipe face model ([source](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)).
