"""B0, the rule baseline of the Final Project: the tossing arm drops early when the tossing wrist
is already at shoulder height or below too long before contact.

    uv run python -m strokes.serve.baseline

Reads data/processed/serve_dataset.npz (python -m strokes.serve.dataset). The only parameter,
the time threshold, is the one with the best macro-F1 on the train split; it is then scored on
the test split. The trained models (M1, M2) must beat it on the same split and metrics.
Writes the scores to experiments/serve/b0.csv for eval/value.py; B0 learns nothing but its
threshold, so its scores on the train split are its validation scores.
"""

import csv

import numpy as np

from core import ROOT
from eval.run_eval import macro_prf
from strokes.serve import dataset

POSITIVE, NEGATIVE = "toss_arm_drops_early", "no_clear_problem"
RESULTS = ROOT / "experiments" / "serve"  # scores and training curves of every model
COLUMNS = ["model", "seed", "split", "video", "player", "truth", "score"]


def save(name: str, rows: list[dict]) -> None:
    """Write rows of `name` (COLUMNS, or the columns of the first row) to RESULTS/<name>.csv."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"{name}.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scored(name: str, seed: int, split: str, data, chosen: np.ndarray, score) -> list[dict]:
    """Rows of COLUMNS for the videos `chosen` in the dataset `data`."""
    return [dict(zip(COLUMNS, (name, seed, split, v, p, t, round(float(s), 5))))
            for v, p, t, s in zip(data["video"][chosen], data["player"][chosen],
                                  data["category"][chosen], score)]  # fmt: skip


def tossing_side(x: np.ndarray) -> str:
    """The arm that tosses in one window of the dataset, "left" or "right": when both wrists rise
    dataset.TOSS torso lengths above their own shoulder up to contact, the first one (the racket
    comes up later); otherwise the lower wrist at contact. Image y grows downward. MediaPipe loses
    the racket wrist in a fast swing, so at contact the tossing hand may still be the higher one:
    7 of EA's serves came out right-handed that way."""
    # ponytail: when MediaPipe never sees the racket wrist rise (3 of EA's serves) the lower wrist
    # at contact still decides; a single arm up cannot be told from a video without a serve (p01).
    first, wrists = {}, {}
    for side in ("left", "right"):
        wrist, shoulder = (
            dataset.JOINTS.index(f"{side}_{joint}") for joint in ("wrist", "shoulder")
        )
        up = np.flatnonzero(x[: dataset.BEFORE + 1, shoulder, 1] - x[: dataset.BEFORE + 1, wrist, 1]
                            >= dataset.TOSS)  # fmt: skip
        first[side], wrists[side] = (up[0] if len(up) else np.inf), wrist
    if (
        np.isfinite(first["left"])
        and np.isfinite(first["right"])
        and first["left"] != first["right"]
    ):
        return min(first, key=first.get)
    return (
        "right"
        if x[dataset.BEFORE, wrists["left"], 1] < x[dataset.BEFORE, wrists["right"], 1]
        else "left"
    )


def drop_time(x: np.ndarray) -> float:
    """Seconds before contact the tossing wrist was last above its shoulder, in one window of
    the dataset."""
    before, side = dataset.BEFORE, tossing_side(x)
    wrist, shoulder = (dataset.JOINTS.index(f"{side}_{joint}") for joint in ("wrist", "shoulder"))
    above = np.flatnonzero(x[: before + 1, wrist, 1] < x[: before + 1, shoulder, 1])
    return (before - above[-1] if len(above) else before + 1) / dataset.FPS


def auroc(positive: np.ndarray, score: np.ndarray) -> float:
    """Chance that a positive scores above a negative, ties counted half."""
    pos, neg = score[positive][:, None], score[~positive]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def predict(score: np.ndarray, threshold: float) -> list[str]:
    return np.where(score >= threshold, POSITIVE, NEGATIVE).tolist()


def main() -> None:
    data = np.load(dataset.OUT)
    labeled = data["valid"] == 1
    score = np.array([drop_time(x) for x in data["x"]])
    truth = data["category"]
    train = labeled & (data["split"] == "train")
    threshold = max(np.unique(score[train]), key=lambda t: macro_prf(
        truth[train].tolist(), predict(score[train], t))[2])  # fmt: skip
    print(f"B0: tossing arm drops early when it is down {threshold:.2f} s or more before contact")
    for split in ("train", "test"):
        chosen = labeled & (data["split"] == split)
        f1 = macro_prf(truth[chosen].tolist(), predict(score[chosen], threshold))[2]
        positive = truth[chosen] == POSITIVE
        print(f"  {split}: {chosen.sum()} videos ({positive.sum()} drop early), macro-F1 {f1:.3f}, "
              f"AUROC {auroc(positive, score[chosen]):.3f}")  # fmt: skip
    chosen = labeled & (data["split"] == "test")
    wrong = [f"{v} ({s:.2f} s, {c})" for v, s, c, p in zip(data["video"][chosen], score[chosen],
             truth[chosen], predict(score[chosen], threshold)) if c != p]  # fmt: skip
    print("  test errors:", ", ".join(wrong) or "none")
    save("b0", [*scored("b0", 0, "validation", data, train, score[train]),
                *scored("b0", 0, "test", data, chosen, score[chosen])])  # fmt: skip


if __name__ == "__main__":
    main()
