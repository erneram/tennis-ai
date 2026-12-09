"""A whole practice session at once: cut it into serves as strokes.serve.split does, analyze each
serve as the app does, and say what the session showed with the page's summary (app.api).

    uv run python -m app.session data/raw/uncut/IMG_2177.MOV [--player ea] [--coach]

--player saves the session in data/history/<player>.json, as the page does, and first prints the
player's last session to compare. --coach also asks Claude, in the cloud, for a practice plan from
the counts of this session and the player's last three (app.coach: needs --group claude and
ANTHROPIC_API_KEY). Needs ffmpeg. Unlike strokes.serve.split, nobody checks the
candidates by eye: a toss caught without a swing, or someone else serving, is one more serve, which
the app's gate usually sends back as one to record again.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from app import api, coach
from core import history, video
from strokes.serve import split

# Median seconds a wrist stays up per serve over which the session is taken as slow motion (as
# app.service.SLOW_MOTION for one serve): 0.93 at real speed in our 376 videos, 1.83 at most.
SLOW_UP = 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--player", help="saves the session in the player's history")
    parser.add_argument("--coach", action="store_true", help="a plan by Claude (sends counts)")
    args = parser.parse_args()
    earlier = history.load(args.player) if args.player else []  # an invalid ID fails first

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
    if earlier:
        print(f"Sesión anterior ({earlier[-1]['date']}): "
              f"{api.session_summary(earlier[-1]['attempts'])['text']}")  # fmt: skip
    summary = api.session_summary(attempts)
    print(f"Esta sesión: {summary['text']} Enfócate en: {summary['focus_label']}. "
          f"{summary['next_focus']}")  # fmt: skip
    if args.coach:
        try:
            advice = coach.plan([s["attempts"] for s in earlier[-3:]] + [attempts])
        except Exception as error:  # noqa: BLE001 - no internet or no key: the summary above stands
            print(f"El coach no respondió ({type(error).__name__}: {error}).")
        else:
            print(f"Coach (Claude): {advice['progress']}\n{advice['plan']}")
    if args.player:
        history.save_session(args.player, attempts)


if __name__ == "__main__":
    main()
