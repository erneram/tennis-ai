"""The measures of strokes/serve/body.FREE against the professionals': how well each tells amateur
serves from professional ones, and the professionals' range the app shows them next to.

    uv run python -m eval.phases

Needs no answers. The rule is eval/body.py's for a measure shown next to the professionals': an
amateurs-against-pros AUROC of body.MIN_SEPARATES or more marks it `described`, and only those
reach the app (app/service.py). The range is the 90th percentile of the professionals trained on
(not the test split nor the fresh clips, body.FRESH), and past it the share of the held-out
professionals and of the amateur serves. Writes experiments/serve/free.csv.
"""

import numpy as np

from strokes.serve import baseline, body, dataset


def main() -> None:
    data = np.load(dataset.OUT)
    judged, player = data["valid"] == 1, data["player"]
    pros = judged & np.char.startswith(player, "pro")
    amateurs = judged & ~pros
    fresh = np.array([str(v).startswith(body.FRESH) for v in data["video"]])
    held = (data["split"] == "test") | fresh
    rows = []
    for aspect, score in body.free(data["x"], data["mask"]).items():
        top = np.percentile(score[pros & ~held], 90)  # higher means further from the pros
        separates = baseline.auroc(amateurs[judged], score[judged])
        rows.append({"aspect": aspect, "measure": body.FREE[aspect],
                     "auroc_pros": round(separates, 3),
                     "pros_median": round(float(np.median(score[pros])), 4),
                     "pros_p90": round(float(top), 4),
                     "held_pros_outside": round(float((score[pros & held] > top).mean()), 3),
                     "outside_amateurs": round(float((score[amateurs] > top).mean()), 3),
                     "described": "yes" if separates >= body.MIN_SEPARATES else ""})  # fmt: skip
        print(f"{aspect}: amateurs against pros AUROC {separates:.2f}; pros median "
              f"{rows[-1]['pros_median']:.2f}, 90th percentile {top:.2f}; past it "
              f"{rows[-1]['held_pros_outside']:.0%} of {(pros & held).sum()} held-out pros and "
              f"{rows[-1]['outside_amateurs']:.0%} of {amateurs.sum()} amateur serves")  # fmt: skip
    baseline.save("free", rows)


if __name__ == "__main__":
    main()
