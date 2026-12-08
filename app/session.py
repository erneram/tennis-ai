"""A whole practice session at once: cut it into serves as strokes.serve.split does, analyze each
serve as the app does, and say what the session showed with the page's summary (app.api).

    uv run python -m app.session data/raw/uncut/IMG_2177.MOV [--player ea]

--player saves the session in data/history/<player>.json, as the page does, and first prints the
player's last session to compare. Needs ffmpeg. Unlike strokes.serve.split, nobody checks the
candidates by eye: a toss caught without a swing, or someone else serving, is one more serve, which
the app's gate usually sends back as one to record again.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from app import api
from core import history, video
from strokes.serve import split

# Median seconds a wrist stays up per serve over which the session is taken as slow motion (as
# app.service.SLOW_MOTION for one serve): 0.93 at real speed in our 376 videos, 1.83 at most.
SLOW_UP = 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--player", help="saves the session in the player's history")
    args = parser.parse_args()
    previous = history.load(args.player)[-1:] if args.player else []  # an invalid ID fails first

    _, frames, points = split.follow(args.video)
    found = split.candidates(video.frame_times(args.video), frames, points)
    if not found:
        raise SystemExit("No encontramos saques en el video.")
    if np.median([c["up"] for c in found]) > SLOW_UP:
        raise SystemExit("El video parece en cámara lenta: pásalo a velocidad real antes "
                         "(README, sesiones en cámara lenta).")  # fmt: skip
    attempts = []
    with tempfile.TemporaryDirectory() as folder:
        for k, candidate in enumerate(found, 1):
            clip, job = Path(folder) / f"s{k:02d}.mp4", f"session-s{k:02d}"
            split.cut_one(args.video, candidate["seconds"], clip)
            (api.OUTPUT_DIR / job).mkdir(exist_ok=True)
            result = api.to_json(job, api.analysis(clip, lambda *a, **k: None))
            print(f"s{k:02d} ({candidate['seconds']:.0f} s): {result['title']}. "
                  f"{result.get('message', '')}", flush=True)  # fmt: skip
            if result["kind"] == "feedback":
                attempts.append(result["record"])
    if not attempts:
        raise SystemExit(f"Ninguno de los {len(found)} saques se pudo analizar.")
    if previous:
        print(f"Sesión anterior ({previous[0]['date']}): "
              f"{api.session_summary(previous[0]['attempts'])['text']}")  # fmt: skip
    summary = api.session_summary(attempts)
    print(f"Esta sesión: {summary['text']} Enfócate en: {summary['focus_label']}. "
          f"{summary['next_focus']}")  # fmt: skip
    if args.player:
        history.save_session(args.player, attempts)


if __name__ == "__main__":
    main()
