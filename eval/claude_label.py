"""Label serves with Claude, in the cloud, for a person to review. Same questions as eval.label:
can the serve be judged, and has the tossing hand already dropped to the shoulder when the racket
is lowest behind the back (toss_arm_drops_early in criteria.yaml). Claude sees one picture per
clip: 12 frames from 0.85 s before contact to just after it, cropped to the player, each with the
wrist heights MediaPipe measured.

    uv run --env-file .env --group claude python -m eval.claude_label ea-16-s01 ea-16-s02 ...

Needs ANTHROPIC_API_KEY, data/raw/<clip>.mp4 and data/processed/pose/<clip>.npz (python -m
core.pose). Writes eval/serve/claude_api_labels.csv with the columns of labels.csv; a person checks
the rows, the ones marked REVISAR first, and copies them into labels.csv. A clip already in
claude_api_labels.csv is skipped. For clips labels.csv already has, it prints how often Claude agrees:
run it first on clips the team labeled.

The frames leave the Mac, so only for videos whose consent covers an AI seeing them. The team's
own videos do. The uploaded ones (up…) do not with the consent of 2026-11-21: they are refused.
"""

import argparse
import base64
import csv
import json
from datetime import date

import cv2
import numpy as np

from core import ROOT, pose
from core.analysis import label
from core.llm import validate
from strokes import base
from strokes.serve import dataset

MODEL = "claude-opus-5-5"
OUT = ROOT / "eval" / "serve" / "claude_api_labels.csv"
STROKE = base.get("serve")
CATEGORY = "toss_arm_drops_early"
CRITERION = base.load(STROKE, "criteria.yaml")["categories"][CATEGORY]
DRILLS = {d["category"]: d["id"] for d in base.load(STROKE, "drills.yaml")["drills"]}
COLUMNS = ("video", "player", "valid", "phase", "category", "drill_id", "notes")
SCHEMA = {
    "type": "object",
    "properties": {
        "valid": {"type": "boolean"},
        "drops_early": {"type": "boolean"},
        "sure": {"type": "boolean"},
        "seen": {"type": "string"},
    },
    "required": ["valid", "drops_early", "sure", "seen"],
    "additionalProperties": False,
}
QUESTION = f"""The picture shows one tennis serve: 12 frames in time order, left to right and \
top to bottom, from 0.85 s before contact with the ball to just after it. Each frame shows the \
seconds to contact, then how high the left (L) and right (R) wrist is above its own shoulder, in \
torso lengths. Those heights come from a pose model and can be wrong; trust the image.

- valid: is it one serve, with the player seen well enough to judge the tossing arm?
- drops_early: find the frame where the racket is lowest behind the back (the racket drop). \
{CRITERION["problem"]} No: {CRITERION["choose"]["good"]}. Yes: {CRITERION["choose"]["bad"]}.
- sure: false when the frames leave room for doubt (dark, blurred, the arm hidden, the racket \
drop between two frames, a value right at the shoulder).
- seen: one sentence in English: where the camera is and where the tossing arm is at the racket \
drop."""
JOINT = {name: pose.LANDMARKS.index(name) for name in pose.LANDMARKS}
H, W = 270, 205  # one frame of the picture


def picture(clip: str) -> np.ndarray:
    """12 frames around contact (dataset.contact), cropped to the player, in 2 rows of 6."""
    data = np.load(dataset.POSE_DIR / f"{clip}.npz", allow_pickle=True)
    keypoints, fps = data["keypoints"], float(data["fps"])
    contact = dataset.contact(keypoints, fps)
    frames = [min(len(keypoints) - 1, max(0, round(contact + s * fps)))
              for s in np.linspace(-0.85, 0.07, 12)]  # fmt: skip
    shoulders = keypoints[:, [JOINT["left_shoulder"], JOINT["right_shoulder"]], :2]
    hips = keypoints[:, [JOINT["left_hip"], JOINT["right_hip"]], :2]
    torso = np.nanmedian(np.linalg.norm(shoulders.mean(1) - hips.mean(1), axis=1))
    points = keypoints[frames[0] : frames[-1] + 1, :, :2].reshape(-1, 2)
    (x0, y0), (x1, y1) = np.nanmin(points, 0), np.nanmax(points, 0)
    top, bottom = y0 - torso, y1 + 0.1 * torso  # room above the head for the ball and the arm
    middle, half = (x0 + x1) / 2, (bottom - top) * W / H / 2
    pad = round(bottom - top)  # the crop may leave the image: black around it
    capture = cv2.VideoCapture(str(ROOT / "data" / "raw" / f"{clip}.mp4"))
    tiles = []
    for f in frames:
        capture.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, image = capture.read()
        if not ok:
            raise ValueError(f"cannot read frame {f}")
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        part = image[
            int(top) + pad : int(bottom) + pad, int(middle - half) + pad : int(middle + half) + pad
        ]
        left, right = (
            shoulders[f, :, 1] - keypoints[f, [JOINT["left_wrist"], JOINT["right_wrist"]], 1]
        ) / torso
        tiles.append(
            label(
                cv2.resize(part, (W, H)),
                f"{(f - contact) / fps:+.2f} L{left:+.1f} R{right:+.1f}",
                0.045,
            )
        )
    capture.release()
    return cv2.vconcat([cv2.hconcat(tiles[:6]), cv2.hconcat(tiles[6:])])


def ask(client, image: np.ndarray) -> dict:
    jpeg = base64.standard_b64encode(cv2.imencode(".jpg", image)[1].tobytes()).decode()
    response = client.messages.create(
        model=MODEL,
        max_tokens=8000,
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg}},
            {"type": "text", "text": QUESTION},
        ]}],
    )  # fmt: skip
    if response.stop_reason != "end_turn":
        raise ValueError(f"Claude stopped with {response.stop_reason}")
    answer = json.loads(next(block.text for block in response.content if block.type == "text"))
    validate(answer, SCHEMA)
    return answer


def row(clip: str, answer: dict) -> dict:
    """The answer as a row of labels.csv (phase, category and drill as eval.label writes them)."""
    note = f"claude-api: labeled by {MODEL} on {date.today()} from 12 frames around contact"
    note += ("" if answer["sure"] else ", REVISAR: not sure") + ". " + answer["seen"].strip()
    out = {"video": f"{clip}.mp4", "player": clip.split("-")[0], "valid": int(answer["valid"]),
           "phase": "", "category": "", "drill_id": "", "notes": note}  # fmt: skip
    if answer["valid"]:
        category = CATEGORY if answer["drops_early"] else "no_clear_problem"
        out |= {"phase": CRITERION["phase"] if answer["drops_early"] else "none",
                "category": category, "drill_id": DRILLS[category]}  # fmt: skip
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clips", nargs="+", help="names in data/raw without .mp4")
    clips = [c.removesuffix(".mp4") for c in parser.parse_args().clips]
    if refused := [c for c in clips if c.startswith("up")]:
        raise SystemExit(
            f"Uploaded videos, their consent does not cover an AI seeing them: {refused}"
        )
    done = {r["video"] for r in csv.DictReader(OUT.open())} if OUT.exists() else set()
    team = {r["video"]: r for r in csv.DictReader(dataset.LABELS.open())}
    import anthropic

    client, agree, compared = anthropic.Anthropic(), 0, 0
    with OUT.open("a", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS)
        if not done:
            writer.writeheader()
        for clip in (c for c in clips if f"{c}.mp4" not in done):
            try:
                new = row(clip, ask(client, picture(clip)))
            except (OSError, ValueError, anthropic.APIError) as error:
                print(f"{clip}: {type(error).__name__}: {error}", flush=True)
                continue
            writer.writerow(new)
            file.flush()
            print(
                f"{clip}: {new['category'] or 'no juzgable'}{' REVISAR' * ('REVISAR' in new['notes'])}",
                flush=True,
            )
            if (old := team.get(new["video"])) is not None:
                compared += 1
                agree += (old["valid"], old["category"]) == (str(new["valid"]), new["category"])
    if compared:
        print(f"Igual que labels.csv en {agree} de {compared}.")


if __name__ == "__main__":
    main()
