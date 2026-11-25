"""Pose estimation with MediaPipe Pose Landmarker (Apache-2.0): 33 landmarks per frame.

The pose model sees only a fixed square around the region that moves (core.video.motion): a player
far from the camera then fills the image, and a bystander is mostly left out. When it misses the
player in part of the serve (a wide shot, a player seen from behind), it looks again inside a
square around the player found by MediaPipe's person detector (extract). Landmarks are mapped back
to pixels of the full frame.
"""

import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from core import ROOT, video

LANDMARKS = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer", "left_ear", "right_ear",
    "mouth_left", "mouth_right", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_pinky", "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
)  # fmt: skip

SKELETON = tuple((c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS)

URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task"
)
DETECTOR_URL = (
    "https://storage.googleapis.com/mediapipe-models/object_detector/"
    "efficientdet_lite2/float16/latest/efficientdet_lite2.tflite"
)
MODELS_DIR = ROOT / "models"  # downloaded weights; ignored by Git
STEP = 5  # the person detector looks at every STEP-th frame of the serve
MARGIN = 0.3  # person heights added on each side of the player's square
FOUND = 0.95  # below this share of the serve with the player, look again with the person detector


def weights(name: str, url: str) -> str:
    """Path of models/<name>, downloaded from `url` the first time."""
    path = MODELS_DIR / name
    if not path.exists():
        MODELS_DIR.mkdir(exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)
    return str(path)


def load(model: str) -> vision.PoseLandmarker:
    """model: lite | full | heavy. Downloads the weights the first time."""
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=weights(f"pose_landmarker_{model}.task", URL.format(v=model))
        ),
        running_mode=vision.RunningMode.VIDEO,  # tracks the person from frame to frame
        num_poses=1,
    )
    return vision.PoseLandmarker.create_from_options(options)


def to_frame(landmarks, box: tuple[int, int, int, int]) -> np.ndarray:
    """(33, 4) array of x, y in pixels of the full frame, z on the same scale as x, visibility.
    `landmarks` are normalized to the box."""
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0  # MediaPipe scales z like x
    return np.array(
        [(p.x * width + x0, p.y * height + y0, p.z * width, p.visibility) for p in landmarks],
        dtype=np.float32,
    )


def people(path: str | Path, first: int, last: int) -> tuple[list[np.ndarray], tuple[int, int]]:
    """Person boxes (n, 5: x0, y0, x1, y1, score) in every STEP-th frame from `first` to `last`,
    from MediaPipe's object detector (EfficientDet-Lite2, COCO), and the frame size (width,
    height). Unlike the pose model's own detector, it finds a person seen from behind."""
    options = vision.ObjectDetectorOptions(
        base_options=BaseOptions(
            model_asset_path=weights("efficientdet_lite2.tflite", DETECTOR_URL)
        ),
        category_allowlist=["person"],
        score_threshold=0.3,
        max_results=5,
    )
    found, size = [], (0, 0)
    with vision.ObjectDetector.create_from_options(options) as detector:
        for index, frame in video.iter_frames(path):
            if index > last:
                break
            size = frame.shape[1], frame.shape[0]
            if index < first or (index - first) % STEP:
                continue
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            boxes = [d.bounding_box for d in result.detections]
            scores = [d.categories[0].score for d in result.detections]
            found.append(np.array([(b.origin_x, b.origin_y, b.origin_x + b.width,
                                    b.origin_y + b.height, s) for b, s in zip(boxes, scores)],
                                  dtype=float).reshape(-1, 5))  # fmt: skip
    return found, size


def player_square(found: list[np.ndarray], motion: tuple[int, int, int, int],
                  size: tuple[int, int], margin: float = MARGIN):  # fmt: skip
    """The square of extract's second look: around the player's boxes in the serve, grown on each
    side by `margin` times their median height, within the frame. In each frame the player is the
    person with the most area inside the box of what moves (people far behind are small), then the
    most sure; the edges are the 5th and 95th percentiles, so one wrong frame does not stretch it.
    None when no frame has a person."""
    # ponytail: one person per frame without tracking; someone bigger than the player inside the
    # moving region (a coach nearer the camera) wins, so extract uses it only as a second look.
    mx0, my0, mx1, my1 = motion
    chosen = []
    for boxes in found:
        if len(boxes):
            x0, y0, x1, y1, score = boxes.T
            inside = (np.clip(np.minimum(x1, mx1) - np.maximum(x0, mx0), 0, None)
                      * np.clip(np.minimum(y1, my1) - np.maximum(y0, my0), 0, None))  # fmt: skip
            chosen.append(boxes[np.lexsort((score, inside))[-1]])
    if not chosen:
        return None
    boxes = np.array(chosen)
    x0, y0 = np.percentile(boxes[:, :2], 5, axis=0)
    x1, y1 = np.percentile(boxes[:, 2:4], 95, axis=0)
    tall = float(np.median(boxes[:, 3] - boxes[:, 1]))
    side = max(x1 - x0, y1 - y0) + 2 * margin * tall
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    return x0, y0, int(min(size[0], cx + side / 2)), int(min(size[1], cy + side / 2))


def landmarks(path: str | Path, model: str, box: tuple[int, int, int, int], fps: float):
    """keypoints (frames, 33, 4) and world (frames, 33, 3) seen inside `box`."""
    x0, y0, x1, y1 = box
    keypoints, world = [], []
    with load(model) as landmarker:
        for index, frame in video.iter_frames(path):
            part = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(part))
            result = landmarker.detect_for_video(image, round(index * 1000 / fps))
            if result.pose_landmarks:
                keypoints.append(to_frame(result.pose_landmarks[0], box))
                world.append([(p.x, p.y, p.z) for p in result.pose_world_landmarks[0]])
            else:
                keypoints.append(np.full((len(LANDMARKS), 4), np.nan, np.float32))
                world.append(np.full((len(LANDMARKS), 3), np.nan))
    return np.stack(keypoints), np.array(world, dtype=np.float32)


def extract(path: str | Path, model: str, before: float = 1.4, after: float = 0.7) -> dict:
    """Landmarks for every frame of the video, NaN where no person was found.

    The pose model first sees the square around what moves. When it finds someone in less than
    FOUND of the serve, it looks again inside player_square and keeps that look if it finds
    someone in more frames of the serve: the pose model finds people by their face and needs them
    big, so a wide shot or a player seen from behind is otherwise missed. Only then, because the
    person detector alone may pick a coach standing closer to the camera than the player.

    keypoints: (frames, 33, 4) from to_frame. world: (frames, 33, 3) in meters, centered on the
    hips. contact: the frame with the most motion. box: the square the pose model saw.
    """
    info = video.probe(path)
    m = video.motion(path, before, after)
    box = m.box
    keypoints, world = landmarks(path, model, box, info.fps)
    serve = slice(m.first, m.last + 1)
    seen = (~np.isnan(keypoints[serve, 0, 0])).sum()
    if seen < FOUND * (m.last + 1 - m.first):
        found, size = people(path, m.first, m.last)
        near = player_square(found, m.box, size)
        if near:
            again, world_again = landmarks(path, model, near, info.fps)
            if (~np.isnan(again[serve, 0, 0])).sum() > seen:
                keypoints, world, box = again, world_again, near
    return {
        "keypoints": keypoints,
        "world": world,
        "fps": info.fps,
        "contact": m.peak,
        "first": m.first,
        "last": m.last,
        "box": np.array(box),
        "model": model,
    }


def draw(frame: np.ndarray, keypoints: np.ndarray, min_visibility: float = 0.5) -> np.ndarray:
    """A copy of the frame with the skeleton of one frame's (33, 4) keypoints drawn on it."""
    out = frame.copy()
    thickness = max(2, round(frame.shape[0] / 360))
    seen = keypoints[:, 3] >= min_visibility  # NaN compares False
    points = [tuple(int(v) for v in p) if ok else None for p, ok in zip(keypoints[:, :2], seen)]
    for a, b in SKELETON:
        if points[a] and points[b]:
            cv2.line(out, points[a], points[b], (0, 255, 0), thickness, cv2.LINE_AA)
    for point in filter(None, points):
        cv2.circle(out, point, thickness * 2, (0, 0, 255), -1, cv2.LINE_AA)
    return out
