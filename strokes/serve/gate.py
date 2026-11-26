"""Whether a video holds a serve the app can judge: a check in front of the serve model.

    uv run python -m strokes.serve.gate

M1e only learned serves (labels with valid = 1), so it answers on anything with an arm up: the
five test videos filmed on Nov 20 (p01, from the front with no racket and no ball) got points to
improve. The gate learns the label `valid` of eval/serve/labels.csv (0: the team could not judge
the video: no serve, a drill without the swing, too dark, and the five test videos; since Nov 26
the serves filmed from behind are judged) on every labeled window but the test split, with M1's
network, augmentation and hyperparameters, fixed in advance: EPOCHS epochs, SEEDS seeds. Its input
says little about who serves (features): the 4 arm heights of M1e, how wide the shoulders and the
hips look (the camera angle) and the share of arm points MediaPipe saw. With the 17 joints instead
it rejected 39 % to 58 % of the serves of a player it never saw: it learned who serves, not
whether there is a serve. Without the two widths (Nov 26) it rejected 2 of 69 serves filmed from
behind of a player left out (27 with them) but 29 of JC's 72 (9 with them), 7 of his 13 with the
fault among them: the arm of a serve with the fault looked like no serve, so the widths stay.

Threshold: the highest that rejects at most MAX_REJECTED of the judgeable serves out of fold.
Checks: out of fold, each player left out, the test split and the five test videos by models that
never saw them, and each test video by models trained with the other four (optimistic: same person,
same day). The app also asks for another video when the tossing wrist never rises above its
shoulder before contact (tossed), which no serve of the dataset does. Writes
experiments/serve/gate.pt and gate.csv.
"""

import numpy as np
import torch

from strokes.serve import baseline, dataset, train

SEEDS, EPOCHS, MAX_REJECTED = 5, 85, 0.05
PATH = baseline.RESULTS / "gate.pt"
FRESH = "p01"  # the player of the five test videos without a serve


def features(x: np.ndarray, mask: np.ndarray):
    """The gate's input for windows of the dataset (with a batch axis), and a mask of ones."""
    up, _ = train.heights(x, mask)
    j = dataset.JOINTS.index

    def width(a, b):
        return np.abs(x[:, :, j(a), 0] - x[:, :, j(b), 0])

    extra = np.stack([width("left_shoulder", "right_shoulder"), width("left_hip", "right_hip"),
                      mask[:, :, train.ARMS].mean(2)], 2)[..., None]  # fmt: skip
    both = np.concatenate([up, extra], 2).astype(np.float32)
    return both, np.ones(both.shape[:3], bool)


def tossed(x: np.ndarray) -> bool:
    """The tossing wrist rose above its shoulder before contact, in one window of the dataset
    (baseline.drop_time is past the window when it never did)."""
    return baseline.drop_time(x) <= dataset.BEFORE / dataset.FPS


def load() -> dict:
    saved = torch.load(PATH)
    models = []
    for weights in saved["weights"]:
        model = train.network(weights["0.weight"].shape[1])
        model.load_state_dict(weights)
        models.append(model.eval())
    return {"models": models, "threshold": saved["threshold"]}


def probability(gate: dict, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """P(a serve the app can judge) per window, the mean over seeds."""
    gx, gm = features(x, mask)
    return np.mean([train.probability(m, gx, gm) for m in gate["models"]], 0)


def main() -> None:
    data = np.load(dataset.OUT)
    video, player, valid, split = (data[k] for k in ("video", "player", "valid", "split"))
    x, mask = features(data["x"], data["mask"])
    y = (valid == 1).astype(np.float32)
    fit = (valid >= 0) & (split != "test")  # what the final gate trains on
    fresh = player == FRESH
    base = fit & ~fresh  # what the checks train on

    def models(chosen):
        return [train.train(x[chosen], mask[chosen], y[chosen], s, EPOCHS, flip=False)[0]
                for s in range(SEEDS)]  # fmt: skip

    def score(nets, chosen):
        return np.mean([train.probability(n, x[chosen], mask[chosen]) for n in nets], 0)

    def rows_of(check, chosen, p):
        return [{"check": check, "video": video[i], "player": player[i], "split": split[i],
                 "valid": int(valid[i]), "p": round(float(q), 4),
                 "tossed": int(tossed(data["x"][i]))}
                for i, q in zip(np.flatnonzero(chosen), p)]  # fmt: skip

    # 1. Out of fold: each video scored by the model of each seed that did not see it
    where = np.flatnonzero(base)
    oof = np.zeros((SEEDS, len(where)))
    for seed in range(SEEDS):
        fold = train.folds(y[where], seed)
        for k in range(train.FOLDS):
            a, b = where[fold != k], where[fold == k]
            net, _ = train.train(x[a], mask[a], y[a], seed, EPOCHS, flip=False)
            oof[seed, fold == k] = train.probability(net, x[b], mask[b])
    oof = oof.mean(0)
    threshold = float(np.quantile(oof[y[where] == 1], MAX_REJECTED))
    rows = rows_of("out of fold", base, oof)
    print(f"Gate out of fold: AUROC {baseline.auroc(y[where] == 1, oof):.3f}, "
          f"threshold {threshold:.3f}")  # fmt: skip

    # 2. Each player left out
    for who in sorted(set(player[base])):
        mine = base & (player == who)
        rows += rows_of("player left out", mine, score(models(base & (player != who)), mine))

    # 3. The test split and the five test videos, by models that never saw them
    unseen = fresh | (split == "test")
    rows += rows_of("unseen", unseen, score(models(base), unseen))

    # 4. Each test video by models trained on everything else but the test split
    for i in np.flatnonzero(fresh):
        chosen = fit.copy()
        chosen[i] = False
        one = np.zeros(len(video), bool)
        one[i] = True
        rows += rows_of("test video left out", one, score(models(chosen), one))

    for row in rows:
        row["rejected"] = int(row["p"] < threshold or not row["tossed"])
    baseline.save("gate", rows)
    for check in ("out of fold", "player left out", "unseen", "test video left out"):
        part = [r for r in rows if r["check"] == check]
        groups = [None] if check != "player left out" else sorted({r["player"] for r in part})
        for group in groups:
            some = [r for r in part if group is None or r["player"] == group]
            good = [r for r in some if r["valid"] == 1]
            bad = [r for r in some if r["valid"] == 0]
            print(f"  {check:19} {group or 'all':7} judgeable rejected "
                  f"{sum(r['rejected'] for r in good)}/{len(good)}, not judgeable caught "
                  f"{sum(r['rejected'] for r in bad)}/{len(bad)}")  # fmt: skip
    for r in rows:
        if r["player"] == FRESH:
            print(f"  {r['check']:19} {r['video']}: P {r['p']:.3f}, "
                  f"{'tossed' if r['tossed'] else 'no toss'}, "
                  f"{'rejected' if r['rejected'] else 'passes'}")  # fmt: skip
    serves = valid == 1
    print(f"  toss rule: {sum(not tossed(w) for w in data['x'][serves])} of {serves.sum()} "
          f"judgeable serves rejected")  # fmt: skip

    # 5. The gate the app uses: everything labeled but the test split, the five test videos too
    final = models(fit)
    torch.save({"weights": [n.state_dict() for n in final], "threshold": threshold}, PATH)
    print(f"{PATH.name}: {SEEDS} seeds, trained on {fit.sum()} videos "
          f"({(fit & (y == 0)).sum()} not judgeable)")  # fmt: skip


if __name__ == "__main__":
    main()
