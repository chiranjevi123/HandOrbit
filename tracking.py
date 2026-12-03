import sys
from pathlib import Path
import tempfile
import urllib.request
import zipfile
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parent
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
DEFAULT_MODEL = ROOT / "models/hand_landmarker.task"
def ensure_model(path=DEFAULT_MODEL):
    path = Path(path).expanduser().resolve()
    if path.is_file():
        if not zipfile.is_zipfile(path):
            raise RuntimeError(f"Invalid model bundle: {path}. Remove it and run again.")
        return path
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Google's pretrained Hand Landmarker to {path} ...", flush=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".download", delete=False) as output:
            temporary = Path(output.name)
            with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
        if not zipfile.is_zipfile(temporary):
            raise RuntimeError("The downloaded model is not a valid MediaPipe task bundle.")
        temporary.replace(path)
        return path
    except OSError as exc:
        raise RuntimeError(f"Could not download model: {exc}\nDownload {MODEL_URL}\n"
                       f"Save it as {path}.") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def create_landmarker(model):
    import mediapipe as mp
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model),
                                          delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def camera_help(index):
    return (f"Cannot read camera {index}. Close other camera apps and try --camera 1.\n"
            "On macOS: System Settings > Privacy & Security > Camera; enable the app "
            "launching Python (Terminal, your IDE, or Codex), then restart that app.")


HAND_CONNECTIONS =(
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(0,17),(17,18),(18,19),(19,20),
)


def open_camera(index=0):
    backend = cv2.CAP_AVFOUNDATION if sys.platform == 'darwin' else cv2.CAP_ANY
    camera = cv2.VideoCapture(index, backend)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(camera_help(index))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    camera.set(cv2.CAP_PROP_FPS, 30)
    return camera


def read_camera(camera, index=0):
    ok, frame = camera.read()
    if not ok:
        raise RuntimeError(camera_help(index))
    return cv2.flip(frame, 1)


def track_hands(landmarker, preview, stamp):
    import mediapipe as mp
    height, width = preview.shape[:2]
    small = cv2.resize(preview, (640, round(height * 640 / width)))
    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    result = landmarker.detect_for_video(image, stamp)
    hands = {}
    for points, labels in zip(result.hand_landmarks, result.handedness):
        label = labels[0].category_name
        if label not in hands:
            hands[label] = np.array([(p.x, p.y, p.z) for p in points])
    return hands


def draw_skeletons(frame, hands):
    height,width=frame.shape[:2]
    for label,points in hands.items():
        xy=np.rint(np.asarray(points)[:,:2]*[width-1,height-1]).astype(np.int32)
        color=(185,255,65) if label=='Left' else (255,160,210)
        for a,b in HAND_CONNECTIONS:
            cv2.line(frame,tuple(xy[a]),tuple(xy[b]),(28,24,20),5,cv2.LINE_AA)
            cv2.line(frame,tuple(xy[a]),tuple(xy[b]),color,2,cv2.LINE_AA)
        for point in xy:
            cv2.circle(frame,tuple(point),4,(28,24,20),-1,cv2.LINE_AA)
            cv2.circle(frame,tuple(point),2,color,-1,cv2.LINE_AA)


def draw_pinches(frame, hands, pinching):
    height, width = frame.shape[:2]
    for label, points in hands.items():
        if pinching.get(label, False):
            xy = np.rint(np.asarray(points)[:, :2] * [width-1, height-1]).astype(np.int32)
            center = tuple(np.rint((xy[4] + xy[8]) / 2).astype(int))
            cv2.circle(frame, center, 10, (245, 250, 255), 2, cv2.LINE_AA)
