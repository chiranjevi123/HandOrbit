# 3D Globe

Control a textured Earth over your webcam using hand gestures. Built with Python, OpenCV, NumPy, and MediaPipe.

## Run

Requires Python 3.12.

```sh
git clone https://github.com/chrisoh-zip/3d-globe.git
cd 3d-globe
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python earth.py
```

The hand-tracking model downloads on first launch. Allow camera access for your terminal. Use `--camera 1` to select another camera.

## Controls

- Pinch with both hands, bring them together, then pull apart to create Earth.
- Keep both hands pinched to move and resize it.
- Hold one pinch and raise the other hand's index and middle fingers to spin left. Swipe left to set the speed; holding the pose sustains it.
- Release the pose to let Earth slow down. Pinch both hands to catch it.
- **R** resets, **F** toggles fullscreen, and **Q / Escape** quits.

The webcam stays visible behind Earth. Hand skeletons and pinch rings show tracking; Earth can cover your hands because there is no depth occlusion.

## Files

- `earth.py`: sphere rendering and application loop.
- `controls.py`: pinch detection, globe placement, and rotation.
- `tracking.py`: webcam, MediaPipe setup, and hand overlays.
- `assets/earth.jpg`: globe texture.
- `tests/test_controls.py`: gesture and rendering checks.

## Checks

```sh
.venv/bin/python -m unittest discover -s tests
.venv/bin/python earth.py --self-test
```

The self-test checks tracking and rendering without opening the webcam.

## Assets

[Earth texture](https://threejs.org/examples/textures/planets/earth_atmos_2048.jpg) from the Three.js examples. [Hand Landmarker](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) pretrained by Google MediaPipe.
