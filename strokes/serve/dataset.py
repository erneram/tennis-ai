"""Training data for the serve model of the Final Project: MediaPipe landmarks around contact.

    uv run python -m strokes.serve.dataset [--labels eval/serve/labels.csv] [--pose DIR --out FILE]

Reads data/processed/pose/<video>.npz (written by `python -m core.pose`) and writes
data/processed/serve_dataset.npz with one window per video: 64 frames at 30 fps aligned on
contact, centered on the hips at contact and in torso lengths, with a mask of the points
MediaPipe did not see. Videos without a valid label stay in the file for pretraining.
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np

from core import ROOT, pose

POSE_DIR = ROOT / "data" / "processed" / "pose"
OUT = ROOT / "data" / "processed" / "serve_dataset.npz"
LABELS = ROOT / "eval" / "serve" / "labels.csv"

FPS = 30
BEFORE, AFTER = 48, 15  # frames before and after contact: from the stance to the landing
JOINTS = (
    "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel", "left_foot_index", "right_foot_index",
)  # fmt: skip
SHOULDERS, HIPS = [1, 2], [7, 8]  # positions in JOINTS
TOSS = 0.4  # torso lengths a wrist rises above the shoulders while the ball goes up
# Never used to train or pretrain: the session filmed on Nov 1 and one professional
TEST_VIDEOS = {f"jc-s{i}" for i in range(28, 44)}
TEST_PLAYERS = {"pro01"}
# Added after the models were chosen: a new amateur and JC after the feedback (recorded on Nov 7)
# and a fourth professional (pro04, slow-motion videos found online, Nov 8). Scored by
# eval/bias.py; trained on only through train.py --more (M1d), never pretrained on. YouTube
# videos found on Nov 9: amateurs in filmed lessons (yt1 to yt3) and the real-speed serves of a
# compilation of several professionals (pro05). p01: five test videos without a serve, filmed on
# Nov 20 from the front with no racket or ball (valid 0), for strokes/serve/gate.py. up: videos
# uploaded to the app (docs/videos-subidos.md), first trained on on Nov 22. hl: a new amateur,
# three practice videos recorded on Dec 10.
NEW = ("ea-", "hl-", "jc-post", "pro04", "pro05", "yt", "p01", "up")


def toss_stretch(keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(frames, 2) height of the left and right wrist above the shoulders in torso lengths (-inf
    where unseen), and the frames of the toss: the longest stretch with a wrist TOSS torso lengths
    above the shoulders, the tossing arm up while the ball rises. Raises ValueError without one."""
    points = keypoints[:, [pose.LANDMARKS.index(j) for j in JOINTS]]
    shoulders, hips = points[:, SHOULDERS, :2].mean(1), points[:, HIPS, :2].mean(1)
    torso = np.nanmedian(np.linalg.norm(shoulders - hips, axis=1))
    above = (shoulders[:, None, 1] - points[:, [5, 6], 1]) / torso  # image y grows downward
    above = np.nan_to_num(above, nan=-np.inf)
    up = np.flatnonzero(above.max(1) >= TOSS)
    if not len(up):
        raise ValueError("no wrist above the shoulders")
    return above, max(np.split(up, np.flatnonzero(np.diff(up) > 1) + 1), key=len)


def contact(keypoints: np.ndarray, fps: float) -> int:
    """Frame of contact: the highest wrist in the second after the toss (toss_stretch). The frame
    with the most motion (core.video.motion) is wrong when someone walks by or the player runs in
    after the serve.

    When the racket wrist rises before the tossing one comes down, the stretch holds the contact
    and the racket wrist falls right after it, as in most serves: contact is the first frame after
    the stretch. The highest wrist in the second after it is then the tossing arm swinging up in the
    landing: 0.3 to 0.9 s late in ea-10-s11, ea-11-s01 and ea-14-s08 until Dec 8."""
    above, toss = toss_stretch(keypoints)
    after = above[toss[-1] + 1 : toss[-1] + 1 + round(fps)]
    if not len(after):
        raise ValueError("the video ends during the toss")
    last = above[toss[-1]].argmax()  # the wrist up when the stretch ends
    if above[toss[0]].argmax() != last and after[:, last].max() < TOSS:
        return int(toss[-1] + 1)
    return int(toss[-1] + 1 + after.max(1).argmax())


def window(keypoints: np.ndarray, fps: float, contact: int) -> tuple[np.ndarray, np.ndarray]:
    """(BEFORE + 1 + AFTER, len(JOINTS), 2) x, y at FPS around contact, with the hips at contact at
    the origin and the median torso as unit, and a mask of the points seen (visibility 0.5 or more,
    inside the video). Unseen points are interpolated in time from the frames where they were seen.
    """
    points = keypoints[:, [pose.LANDMARKS.index(j) for j in JOINTS]]
    seen = points[..., 3] >= 0.5  # NaN compares False
    times = np.arange(len(points)) / fps
    wanted = contact / fps + np.arange(-BEFORE, AFTER + 1) / FPS
    x = np.zeros((len(wanted), len(JOINTS), 2), np.float32)
    for j in range(len(JOINTS)):
        if seen[:, j].any():
            for c in range(2):
                x[:, j, c] = np.interp(wanted, times[seen[:, j]], points[seen[:, j], j, c])
    nearest = np.clip(np.round(wanted * fps).astype(int), 0, len(points) - 1)
    inside = (wanted >= 0) & (wanted <= times[-1])
    mask = seen[nearest] & inside[:, None]
    hips = x[:, HIPS].mean(1)
    torso = np.median(np.linalg.norm(x[:, SHOULDERS].mean(1) - hips, axis=1))
    return (x - hips[BEFORE]) / torso, mask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--pose", type=Path, default=POSE_DIR, help="folder of pose files")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    rows = csv.DictReader(args.labels.read_text().splitlines())
    labels = {Path(r["video"]).stem: r for r in rows}
    columns = ("x", "mask", "video", "player", "valid", "category", "split", "contact", "video_fps")
    data = {name: [] for name in columns}
    for path in sorted(args.pose.glob("*.npz")):
        result = np.load(path)
        keypoints, fps = result["keypoints"], float(result["fps"])
        try:
            frame = contact(keypoints, fps)
        except ValueError as error:
            print(f"{path.stem}: skipped, {error}")
            continue
        if abs(frame - int(result["contact"])) > 0.3 * fps:
            print(f"{path.stem}: contact at frame {frame}, the most motion at {result['contact']}")
        x, mask = window(keypoints, fps, frame)
        label = labels.get(path.stem)
        player = re.split(r"[-_]", path.stem)[0]
        valid = int(label["valid"]) if label and label["valid"] else -1  # -1: not labeled
        category = label["category"] if valid == 1 else ""
        test = path.stem in TEST_VIDEOS or player in TEST_PLAYERS
        split = "test" if test else "new" if path.stem.startswith(NEW) else "train"
        values = (x, mask, path.stem, player, valid, category, split, frame, fps)
        for name, value in zip(columns, values):
            data[name].append(value)
    data = {name: np.array(values) for name, values in data.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data, joints=np.array(JOINTS), fps=FPS, before=BEFORE)
    seen = data["mask"].mean()
    print(f"{len(data['video'])} videos, {seen:.0%} of points seen; labels {args.labels.name}")
    for split in ("train", "test", "new"):
        chosen = (data["split"] == split) & (data["valid"] == 1)
        names, counts = np.unique(data["category"][chosen], return_counts=True)
        labeled = dict(zip(names.tolist(), counts.tolist()))
        print(f"  {split}: {(data['split'] == split).sum()} videos, labeled {labeled}")


if __name__ == "__main__":
    main()
