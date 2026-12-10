"""What the Serve Lab app runs: one analysis of a video with the team's own model, and the demo
cache. Used by the web app's API (app/api.py).

One analysis: MediaPipe finds the body in every frame (core.pose), the serve model says whether
the tossing arm drops early and which joints and moments the answer rests on
(strokes/serve/model.py), the gate asks for another video when there is no serve to judge
(strokes/serve/gate.py), and the frames around contact become key moments and a slow motion with
the skeleton drawn. The answer is a list of up to MAX_POINTS points to improve (points): the
tossing arm and the aspects of the body in experiments/serve/points.csv (eval/body.py --levels),
each with how often it was right on validation, its level (LEVELS) and its drill; and every part
of the serve the app looked at, in the order of the motion (parts), the points among them. The
toss height and the body measures that separate amateurs from professionals (those of points.csv
and of experiments/serve/free.csv, eval/phases.py) are shown next to the professionals' in the
part they measure. What the player reads is in plain words
(PLAIN, TRUST, BARS); the numbers go into each point's technical detail. No language model and no
internet.
"""

import csv
import hashlib
import json
import shutil
import sys
import tempfile
import time
import unicodedata
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from core import ROOT, load_config, pose, video
from core.analysis import InsufficientEvidence, check_video, label, resize
from strokes import base
from strokes.serve import body, dataset, gate, model

CONFIG = load_config()
STROKE = base.get("serve")
DRILLS = {d["id"]: d for d in base.load(STROKE, "drills.yaml")["drills"]}
MODEL = model.load(CONFIG["serve"]["model"])
GATE = gate.load()
WEIGHTS = (model.baseline.RESULTS / f"{MODEL['name']}.pt").read_bytes() + gate.PATH.read_bytes()
CONFIDENCE = {"high": "alta", "medium": "media", "low": "baja"}
OUTPUT_DIR = Path(tempfile.mkdtemp(prefix="servelab-"))
MIN_FOUND = 0.5  # share of frames with a person, under which the video is recorded again
# Share of arm points MediaPipe saw around contact. On the train split the 7 serves the team could
# not judge saw 0.58 to 0.82 and the others 0.77 or more: under MIN_SEEN (3 of the 7, no judgeable
# one) the video is recorded again, under SURE_SEEN the answer is at most of low confidence.
MIN_SEEN, SURE_SEEN = 0.7, 0.85
# Seconds from the start of the toss to contact over which the video is taken as slow motion. At
# real speed: median 1.06, 2.13 at most in our 376 videos; a phone's slow motion (4x or 8x) shows
# 2.3 s or more, and the models then see a fourth of the serve: a 4x copy of ea-13-s01 passed the
# gate and came out as dropping early.
SLOW_MOTION = 2.5
SURE_MARGIN = 0.15  # distance of the probability to the threshold for a high confidence
SMALL_FALL = 0.02  # an occlusion fall under it moves the answer too little to name a reason
IMAGE_SIDE = 720  # longest side of the key moments and the slow motion
# Joints of the app model's occlusion map (model.PARTS or model.HEIGHT_PARTS) in Spanish
SPANISH = {"tossing": "lanza", "racket": "raqueta", "shoulder": "Hombro", "elbow": "Codo",
           "wrist": "Muñeca"}  # fmt: skip
PARTS = [f"{SPANISH[joint]} ({SPANISH[arm]})" for arm, joint in map(str.split, MODEL["parts"])]
# The professionals' toss height (eval/improvement.py), and what the app says about the tossing
# arm and each aspect of the body (eval/body.py --levels): a point to improve from a model or from
# its measure against the professionals' range, or the measure next to the professionals' and no
# point
_RESULTS = model.baseline.RESULTS
PROS_TOSS = {r["measure"]: float(r["value"]) for r in csv.DictReader((_RESULTS / "improvement.csv").open())
             if r["group"] == "professionals"}  # fmt: skip
POINTS = {r["aspect"]: r for r in csv.DictReader((_RESULTS / "points.csv").open())
          if r["level"] or r["described"]}  # fmt: skip
# The measures the "Cuerpo" form asks nothing about that tell amateurs from professionals: next to
# the professionals' range only, as a measure of points.csv with no level and no precision
POINTS |= {r["aspect"]: r | {"level": "", "source": "", "model": "", "precision": ""}
           for r in csv.DictReader((_RESULTS / "free.csv").open()) if r["described"]}  # fmt: skip
BODY = {
    name: body.load(name)
    for name in {r["model"] for aspect, r in POINTS.items() if aspect != "toss"} - {""}
}
BODY_WEIGHTS = b"".join((_RESULTS / name).read_bytes()
                        for name in ["points.csv", "free.csv", *(f"{m}.pt" for m in sorted(BODY))])  # fmt: skip
LEVELS = {"validated": "Modelo validado", "trial": "Modelo en prueba",
          "measure": "Medida frente a profesionales", "exploratory": "Modelo exploratorio",
          "value": "Modelo elegido por valor"}  # fmt: skip
MAX_POINTS = 3  # points to improve one analysis gives at most
# The parts of the serve the app speaks of, in the order of the motion: name and drill
ASPECTS = {"toss": ("Brazo que lanza", "toss_hold"), "legs": ("Piernas", "knee_load"),
           "racket_drop": ("Caída de la raqueta", None), "jump": ("Impulso hacia arriba", None),
           "arm_at_contact": ("Brazo al impacto", "high_reach"),
           "trunk": ("Cuerpo hacia la cancha", None),
           "landing": ("Aterrizaje", "land_and_hold")}  # fmt: skip
# Each part of the serve in plain words, for a player who reads no numbers, as the questions of
# the labeling forms put it: what the app saw when it marks the part ("back" when its measure is
# under zero and "short" when it is under the professionals' range, else "improve"), what it saw
# when it does not ("fine"), and what to aim for ("goal")
PLAIN = {
    "toss": {
        "improve": "Bajas muy pronto el brazo con el que lanzas la pelota: cuando la raqueta va a "
                   "subir a pegarle, esa mano ya está a la altura del hombro o más abajo.",
        "fine": "Mantienes arriba el brazo con el que lanzas la pelota hasta que la raqueta sube "
                "a pegarle.",
        "goal": "Lo ideal: que siga arriba, apuntando a la pelota, hasta que la raqueta empiece a "
                "subir.",
    },
    "legs": {
        "short": "Casi no doblas las rodillas antes de subir a pegarle.",
        "improve": "Doblas poco las rodillas antes de subir a pegarle.",
        "fine": "Doblas las rodillas antes de subir a pegarle.",
        "goal": "Lo ideal: rodillas dobladas y la cadera baja, como para saltar.",
    },
    "racket_drop": {
        "improve": "Antes de subir a pegarle, tu raqueta casi no cae detrás de la espalda.",
        "fine": "Antes de subir a pegarle, tu raqueta cae detrás de la espalda.",
        "goal": "Lo ideal: que caiga detrás de la espalda, como si te rascaras, y luego suba hacia "
                "la pelota.",
    },
    "jump": {
        "improve": "Al subir a pegarle te impulsas poco con las piernas: tu cadera sube menos que "
                   "la de los profesionales.",
        "fine": "Al subir a pegarle te impulsas hacia arriba con las piernas.",
        "goal": "Lo ideal: empujar el piso con las piernas para que todo el cuerpo suba hacia la "
                "pelota.",
    },
    "arm_at_contact": {
        "improve": "Le pegas a la pelota más abajo de lo que alcanzas: al pegarle, tu brazo no "
                   "llega estirado hacia arriba.",
        "fine": "Le pegas a la pelota arriba, con el brazo estirado.",
        "goal": "Lo ideal: el brazo estirado, casi vertical, pegándole lo más alto que alcanzas.",
    },
    "trunk": {
        "back": "Al pegarle, tu cuerpo se va hacia atrás en vez de ir hacia la cancha.",
        "improve": "Al pegarle, tu cuerpo va casi derecho; el de los profesionales ya va "
                   "inclinado hacia la cancha.",
        "fine": "Al pegarle, tu cuerpo va inclinado hacia la cancha.",
        "goal": "Lo ideal: pegarle con el cuerpo yendo hacia adelante, hacia dentro de la cancha.",
    },
    "landing": {
        "back": "Después de pegarle te vas hacia atrás en vez de entrar a la cancha.",
        "short": "Después de pegarle avanzas poco: caes casi en el mismo lugar.",
        "improve": "Después de pegarle no terminas hacia adelante y en equilibrio.",
        "fine": "Después de pegarle caes hacia adelante, dentro de la cancha.",
        "goal": "Lo ideal: caer hacia adelante, dentro de la cancha, sobre el pie de adelante y en "
                "equilibrio.",
    },
}  # fmt: skip
# How far to trust a point, from how often it was right on validation (the precision of
# points.csv, at least): the key and the words of its badge, and what the badge means. In words,
# not "7 de cada 10": a player who sees the app for the first time has nothing to read that against
SURE = (
    (0.9, "high", "Muy probable", "Cuando la app marca esto, casi siempre tiene razón."),
    (0.7, "medium", "Probable", "Cuando la app marca esto, suele tener razón, pero no siempre."),
    (0.4, "low", "En duda", "Cuando la app marca esto, se equivoca seguido."),
    (0.0, "low", "En duda", "Cuando la app marca esto, se equivoca más veces de las que acierta."),
)  # fmt: skip
# What each level means for the player, after what the badge means (SURE)
TRUST = {"validated": "Pasó todas nuestras pruebas.",
         "trial": "Todavía lo estamos probando con más jugadores.",
         "measure": "Sale de comparar tu video con saques de profesionales; no es un diagnóstico.",
         "exploratory": "Con un jugador que la app nunca ha visto puede fallar más.",
         "value": "Tómalo como una sugerencia, no como un hecho."}  # fmt: skip
# What each bar of the comparison with the professionals shows
BARS = {
    "toss": "Qué tan arriba sigue tu mano de lanzamiento cuando la raqueta está atrás.",
    "legs": "Cuánto bajas la cadera al doblar las rodillas.",
    "racket_drop": "Cuánto cae tu raqueta detrás de la espalda antes de subir a pegarle.",
    "jump": "Cuánto sube tu cadera desde las rodillas dobladas hasta el golpe.",
    "arm_at_contact": "Qué tan arriba le pegas a la pelota.",
    "trunk": "Qué tan adelante, hacia la cancha, van tus hombros al pegarle.",
    "landing": "Cuánto avanzas después de pegarle.",
}
# Each aspect of the body as a number, for the technical detail: its audited measure
# (body.measures: higher means more to improve; negated here it is a distance where more is better)
BODY_TEXT = {
    "legs": "la cadera baja {:.2f} torsos antes del salto",
    "racket_drop": "antes de subir a pegarle, la muñeca de la raqueta cae {:.2f} torsos",
    "arm_at_contact": "al impacto, la muñeca de la raqueta llega {:.2f} torsos sobre su hombro",
    "landing": "después del impacto, la cadera avanza {:.2f} torsos",
}
# The same when the distance comes out under zero: the hips never go under where they stood, or
# end behind where they were at contact
UNDER_ZERO = {
    "legs": "antes del salto, la cadera no baja: queda {:.2f} torsos más arriba que al empezar",
    "landing": "después del impacto, la cadera retrocede {:.2f} torsos",
}
# What a part can be on one serve (state): a point to improve, fine, or for a measure with no
# point, outside or inside the professionals' range; or not seen in the video
STATES = {"improve": "A mejorar", "fine": "Sin problema", "outside": "Distinto a los profesionales",
          "inside": "Parecido a los profesionales", "unseen": "No se ve en el video"}  # fmt: skip
# The parts the app says nothing about, unless points.csv or free.csv has them: the aspects of
# the "Cuerpo" form, and two whose measures did not tell amateurs from professionals (body.FREE)
UNCHECKED = [text for aspect, text in {
    "legs": "las piernas", "shoulders": "los hombros", "trophy": "la posición de trofeo",
    "racket_at_peak": "dónde está la raqueta cuando la pelota llega arriba",
    "racket_drop": "la caída de la raqueta", "arm_at_contact": "el brazo al impacto",
    "landing": "el aterrizaje", "follow_through": "cómo terminas el golpe"}.items()
    if aspect not in POINTS]  # fmt: skip
LEGS = ("legs", "jump", "landing")  # aspects read from the legs and hips: they need them seen
# Camera behind the player looking at the net (answer["view"], from the shoulder width): the models
# of the legs and the landing and the trunk's measure read where the body moves across the image,
# which from behind is depth, and the jump's range comes from side views: none was checked there;
# the tossing arm, the racket and the toss height are heights
# ponytail: a camera in front of the player (at the net) looks the same and is taken as behind
SIDE_ONLY = ("legs", "jump", "trunk", "landing")
# What the model of the tossing arm is worth from behind (Nov 26), on serves it never trained on
# (6 YouTube players and JC's first 7, eval/serve/labels.csv): it marked 4 of 82 without the
# problem and found 3 of the 5 with it, which come from two players only
BEHIND = ("Desde atrás lo probamos en pocos saques: lo marcó de más en 4 de 82 sin el problema y "
          "encontró 3 de 5 con él; con tan pocos todavía no sabemos bien cuántos encuentra desde "
          "esa vista.")  # fmt: skip
ANSWER = 10  # what a saved answer holds (10: body.free); a new one remakes the cache
# Each key moment: its name, the aspect it shows and the part of the body drawn in orange
MOMENTS = {"bend": ("Piernas flexionadas", "legs", "legs"),
           "arm_up": ("Brazo que lanza arriba", None, "toss"),
           "arm_down": ("La muñeca baja del hombro", "toss", "toss"),
           "contact": ("Impacto", "arm_at_contact", "racket"),
           "landing": ("Aterrizaje", "landing", "legs")}  # fmt: skip
ORANGE = {"toss": "el brazo que lanza", "racket": "el brazo de la raqueta", "legs": "las piernas"}

# Demo mode (uv run python -m app.api --demo): the videos in data/demo/ are analyzed once at start
# and their answers saved in data/processed/demo_cache/, so at the presentation they show at once.
DEMO = "--demo" in sys.argv
DEMO_DIR = ROOT / "data" / "demo"
CACHE_DIR = ROOT / "data" / "processed" / "demo_cache"
DEMO_VIDEOS = sorted(p for p in DEMO_DIR.glob("*") if DEMO and p.suffix.lower() in (".mp4", ".mov"))
DEMO_FOLDERS: set[Path] = set()  # cache folders of the demo videos; visitors' videos are not saved

RECORDING_TIPS = """**Cómo grabar el saque** (guía completa: docs/grabacion.md)
- Teléfono horizontal, a la altura del pecho y recto, a unos 6 m, lente 1x sin zoom.
- De lado: la cámara mira tu pecho o tu espalda, sobre la prolongación de la línea de fondo.
- O detrás de ti, mirando hacia la red: ahí no medimos piernas ni aterrizaje.
- Todo el cuerpo y la raqueta arriba dentro del cuadro, sin el sol detrás de ti.
- Un solo saque por video, de 4 a 8 segundos, a 1080p y 60 fps, sin el modo Cámara lenta."""


def confidence(answer: dict) -> str:
    """high when every seed agrees, MediaPipe saw the arms and the probability is far from the
    threshold; low when the seeds disagree or many arm points were not seen; at most medium from
    behind (BEHIND)."""
    agree = all((s >= answer["threshold"]) == answer["drops_early"] for s in answer["seeds"])
    if not agree or answer["seen"] < SURE_SEEN:
        return "low"
    far = abs(answer["probability"] - answer["threshold"]) >= SURE_MARGIN
    return "high" if far and answer.get("view") != "behind" else "medium"


def certainty(answer: dict) -> str:
    """How far the answer can be trusted, in Spanish: seeds, points seen and test rates."""
    side = [(s >= answer["threshold"]) == answer["drops_early"] for s in answer["seeds"]]
    text = (f"{sum(side)} de {len(side)} versiones del modelo coinciden y MediaPipe vio el "
            f"{answer['seen']:.0%} de los puntos de tus brazos. En los videos de prueba, el "
            f"modelo encontró el problema en {MODEL['test_tpr']:.0%} de los saques que lo tenían "
            f"y recomendó el ejercicio de más en {MODEL['test_fpr']:.0%} de los que no.")  # fmt: skip
    return f"{text} {BEHIND}" if answer.get("view") == "behind" else text


def observation(answer: dict) -> str:
    """What the landmarks show, with B0's measure: when the tossing wrist goes below its
    shoulder."""
    if answer["drop_seconds"] > dataset.BEFORE / dataset.FPS:
        return ("En los 1.6 s antes del impacto no vemos tu muñeca de lanzamiento arriba del "
                "hombro.")  # fmt: skip
    if answer["drop_seconds"] == 0:
        return "Tu muñeca de lanzamiento sigue arriba del hombro en el momento del impacto."
    return f"Tu muñeca de lanzamiento baja del hombro {answer['drop_seconds']:.2f} s antes del impacto."


def reason(answer: dict) -> str:
    """The joint and stretch that move the answer most (occlusion), in Spanish."""
    fall = np.array(answer["occlusion"])
    j, k = np.unravel_index(fall.argmax() if answer["drops_early"] else fall.argmin(), fall.shape)
    if abs(fall[j, k]) < SMALL_FALL:
        return ("Ningún tramo por sí solo cambia mucho la respuesta: el modelo mira el movimiento "
                "completo del brazo.")  # fmt: skip
    start = model.seconds(model.STARTS[k])
    when = stretch_text(start, start + model.BIN / dataset.FPS)
    if answer["drops_early"]:
        return f"Lo que más pesa hacia «baja antes de tiempo»: {PARTS[j].lower()} {when}."
    return f"Lo que más se parece a un saque sin el problema: {PARTS[j].lower()} {when}."


def toss_height(answer: dict) -> dict:
    """The serve's toss height next to the professionals' median and 10th percentile."""
    height = answer["toss_height"]
    median = PROS_TOSS["toss height (median, torso lengths)"]
    floor = PROS_TOSS["toss height (10th percentile, torso lengths)"]
    return {"aspect": "toss", "label": "Altura de la mano que lanza",
            "caption": BARS["toss"], "value": round(height, 2),
            "pros_median": round(median, 2), "pros_floor": round(floor, 2),
            "in_range": height >= floor}  # fmt: skip


def measured(aspect: str, answer: dict) -> tuple[str, str]:
    """An aspect's measure of the serve and the professionals', as numbers, in Spanish."""
    sentence, row = BODY_TEXT[aspect], POINTS[aspect]
    pros = (f"En los profesionales, la mediana es {-float(row['pros_median']):.2f} y 9 de cada 10 "
            f"llegan a {-float(row['pros_p90']):.2f} o más.")  # fmt: skip
    value = -answer["body"][aspect]
    if value < 0 and aspect in UNDER_ZERO:
        sentence, value = UNDER_ZERO[aspect], -value
    return sentence.format(value).capitalize() + ".", pros


def compared(answer: dict) -> dict[str, dict]:
    """The measures that separate amateurs from professionals next to the professionals', by the
    part they measure: the toss height and those of the body (`described` in POINTS). Each is a
    bar on the page, with what it shows in plain words (BARS)."""
    return {m["aspect"]: m for m in [toss_height(answer)] + [
        {"aspect": aspect, "label": ASPECTS[aspect][0], "caption": BARS[aspect],
         "value": round(-answer["body"][aspect], 2),
         "pros_median": round(-float(row["pros_median"]), 2),
         "pros_floor": round(-float(row["pros_p90"]), 2),
         "in_range": answer["body"][aspect] <= float(row["pros_p90"])}
        for aspect, row in POINTS.items() if row["described"]]}  # fmt: skip


def sure(precision: float) -> tuple[str, str, str]:
    """How far to trust a point that was right `precision` of the times on validation: the key
    and the words of its badge, and what it means (SURE)."""
    return next(row[1:] for row in SURE if precision >= row[0])


def described(aspect: str, status: str, answer: dict) -> str:
    """What the app saw of one aspect, in plain words (PLAIN): marked ("improve", or "outside"
    the professionals' range) or not, and for a marked aspect of the body how far its measure is
    from the professionals', without the number."""
    words, marked = PLAIN[aspect], status in ("improve", "outside")
    if marked and aspect in answer["body"]:
        value = -answer["body"][aspect]
        for name, under in (("back", 0), ("short", -float(POINTS[aspect]["pros_p90"]))):
            if name in words and value < under:
                return words[name]
    return words["improve" if marked else "fine"]


def evidence(aspect: str, answer: dict) -> str:
    """How far a point can be trusted, with its rates on our videos and its level, in Spanish:
    part of the technical detail."""
    row = POINTS[aspect]
    rates = (f"En validación acertó {float(row['precision']):.0%} de las veces que lo marcó y lo "
             f"marcó en {float(row['pros_rate']):.0%} de los saques profesionales.")  # fmt: skip
    if aspect == "toss":
        agree = sum((s >= answer["threshold"]) == answer["drops_early"] for s in answer["seeds"])
        return (f"{agree} de {len(answer['seeds'])} versiones del modelo coinciden. {rates} En "
                f"los videos de prueba encontró el problema en {MODEL['test_tpr']:.0%} de los "
                f"saques que lo tenían y lo marcó de más en {MODEL['test_fpr']:.0%} de los que no. "
                "El modelo se eligió por su valor; con las reglas de los demás puntos no tendría "
                "nivel." + (f" {BEHIND}" if answer.get("view") == "behind" else ""))  # fmt: skip
    if row["source"] == "measure":
        return ("Es una medida de la pose, sin entrenar: quedas fuera del rango de 9 de cada 10 "
                f"profesionales. De los saques amateur fuera de ese rango, {float(row['precision']):.0%} "
                "tenían este problema según quien los etiquetó. No es un diagnóstico.")  # fmt: skip
    mine = answer["needs_work"][aspect]
    cut = BODY[row["model"]]["thresholds"][aspect]
    marks = (f"{sum(s >= cut for s in mine['seeds'])} de {len(mine['seeds'])} versiones del "
             f"modelo lo marcan. {rates} ")  # fmt: skip
    if row["level"] == "exploratory":
        return marks + ("Es exploratorio: entrenado sin un jugador y probado en él, no llegó a la "
                        f"regla ({float(row['new_player']):.2f}). Puede fallar con jugadores "
                        "nuevos.")  # fmt: skip
    return marks + "Está en prueba: falta probarlo con más jugadores nuevos."


def state(aspect: str, answer: dict) -> tuple[str, float]:
    """What one aspect of POINTS is on this serve (STATES), and for an aspect with a level how far
    past its threshold: the tossing arm by the app's model, an aspect of the body by its body
    model or by its measure past the professionals' range. An aspect read from the legs is unseen
    when MediaPipe did not see them, and the landing when the video ends before it."""
    row = POINTS[aspect]
    if aspect in SIDE_ONLY and answer.get("view") == "behind":
        return "unseen", 0.0
    if aspect in LEGS and (answer["legs_seen"] < MIN_SEEN
                           or (aspect == "landing" and not answer["landing_seen"])):  # fmt: skip
        return "unseen", 0.0
    if not row["level"]:  # next to the professionals' range only
        return ("outside" if answer["body"][aspect] > float(row["pros_p90"]) else "inside"), 0.0
    if aspect == "toss":
        margin = answer["probability"] - answer["threshold"]
    elif row["source"] == "model":
        margin = (answer["needs_work"][aspect]["probability"]
                  - BODY[row["model"]]["thresholds"][aspect])  # fmt: skip
    else:
        margin = (answer["body"][aspect] - float(row["threshold"])) / float(row["scale"])
    return ("improve" if margin >= 0 else "fine"), margin


def detail(aspect: str, answer: dict) -> str:
    """The numbers behind a point, for who asks for them: its level, what the landmarks show
    (distances in torso lengths) and its rates (evidence)."""
    shown = (observation(answer) if aspect == "toss" else
             " ".join(measured(aspect, answer)) + " Las distancias van en largos de torso.")  # fmt: skip
    return f"{LEVELS[POINTS[aspect]['level']]}. {shown} {evidence(aspect, answer)}"


def points(answer: dict) -> list[dict]:
    """Up to MAX_POINTS points to improve: the aspects of POINTS with a level that are past their
    threshold (state), the one that was right most often on validation first (the precision of
    points.csv) and, between two alike, the furthest past. Each says what the app saw and what to
    aim for in plain words and how far to trust it (SURE, then TRUST for its level), and keeps
    the numbers apart (detail)."""
    found = []
    for aspect, (name, drill) in ASPECTS.items():
        row = POINTS.get(aspect)
        if not row or not row["level"]:
            continue
        status, margin = state(aspect, answer)
        if status == "improve":
            key, badge, means = sure(float(row["precision"]))
            found.append((float(row["precision"]), margin, {
                "aspect": aspect, "label": name, "level": row["level"],
                "level_label": LEVELS[row["level"]], "precision": float(row["precision"]),
                "sure": key, "sure_label": badge,
                "seen": described(aspect, status, answer), "goal": PLAIN[aspect]["goal"],
                "trust": f"{means} {TRUST[row['level']]}", "detail": detail(aspect, answer),
                "drill_id": drill}))  # fmt: skip
    found.sort(key=lambda point: point[:2], reverse=True)
    return [point for *_, point in found[:MAX_POINTS]]


def parts(answer: dict, found: list[dict]) -> list[dict]:
    """Every part of the serve the app looked at, in the order of the motion and in plain words:
    one of the points `found` (`point`: its place among them, from 1), fine, next to the
    professionals' range (a measure with no point, with how often the amateur serves outside it
    were marked), not seen, or past its threshold with MAX_POINTS surer points before it. A part
    seen with a measure next to the professionals' has it (`measure`, compared)."""
    said, bars, out = [point["aspect"] for point in found], compared(answer), []
    for aspect, (name, _) in ASPECTS.items():
        if aspect not in POINTS:
            continue
        status, _ = state(aspect, answer)
        part = {"aspect": aspect, "label": name, "status": status, "status_label": STATES[status]}
        if aspect in said:
            part["point"] = said.index(aspect) + 1
        if status == "unseen":
            part["seen"] = ("Desde atrás no lo medimos: graba de lado para verlo."
                            if aspect in SIDE_ONLY and answer.get("view") == "behind" else
                            "No vimos bien tus piernas: graba con todo el cuerpo dentro del cuadro."
                            if answer["legs_seen"] < MIN_SEEN else
                            "El video termina antes de que aterrices: deja medio segundo después "
                            "del golpe.")  # fmt: skip
        else:
            part["seen"] = described(aspect, status, answer)
        if status in ("improve", "outside"):
            part["goal"] = PLAIN[aspect]["goal"]
        if status == "inside":
            part["note"] = "Es solo una observación."
        if status == "outside":
            precision = POINTS[aspect]["precision"]
            part["note"] = "Es solo una observación, sin ejercicio. " + (
                sure(float(precision))[2] if precision else
                "Sale de comparar tu video con saques de profesionales; nadie lo ha revisado a ojo.")  # fmt: skip
        if status == "improve" and aspect not in said:
            part["note"] = (f"También lo marcamos, pero damos {MAX_POINTS} puntos como máximo y los "
                            "otros son más probables.")  # fmt: skip
        if aspect in bars and status != "unseen":
            part["measure"] = bars[aspect]
        out.append(part)
    return out


def stretch_text(start: float, stop: float) -> str:
    if stop <= 0:
        return f"entre {-start:.2f} y {-stop:.2f} s antes del impacto"
    if start >= 0:
        return f"entre {start:.2f} y {stop:.2f} s después del impacto"
    return f"de {-start:.2f} s antes a {stop:.2f} s después del impacto"


def moments(keypoints: np.ndarray, fps: float, answer: dict) -> dict[str, int]:
    """Source frame of each key moment (MOMENTS), in the order they happen: the knees most bent,
    the tossing wrist at its highest, the last frame with it above the shoulder when the arm
    drops early, contact where the racket wrist is highest (body.instants) and, when the video
    goes on, the landing 0.5 s after the contact the window was cut at."""
    contact = answer["contact"]
    at = lambda frames: contact + round(frames / dataset.FPS * fps)  # frames of the window
    start = max(at(-dataset.BEFORE), 0)
    wrist = keypoints[
        start : contact + 1, pose.LANDMARKS.index(f"{answer['tossing_side']}_wrist"), 1
    ]
    frames = {"bend": max(at(answer["frames"]["bend"]), start)}
    if not np.isnan(wrist).all():
        frames["arm_up"] = start + int(np.nanargmin(wrist))  # image y grows downward
    if answer["drops_early"] and answer["drop_seconds"] <= dataset.BEFORE / dataset.FPS:
        frames["arm_down"] = contact - round(answer["drop_seconds"] * fps)
    frames["contact"] = max(at(answer["frames"]["contact"]), start)
    if answer["landing_seen"]:
        frames["landing"] = at(dataset.AFTER)
    return dict(sorted(frames.items(), key=lambda moment: moment[1]))


def chains(moment: str | None, side: str) -> list[list[str]]:
    """The landmarks joined in orange at a key moment (MOMENTS): the tossing arm, the racket arm
    or both legs."""
    part = MOMENTS[moment][2] if moment else None
    if part == "legs":
        return [[f"{s}_{joint}" for joint in ("hip", "knee", "ankle")] for s in ("left", "right")]
    arm = {"toss": side, "racket": "left" if side == "right" else "right"}.get(part)
    return [[f"{arm}_{joint}" for joint in ("shoulder", "elbow", "wrist")]] if arm else []


def close_up(keypoints: np.ndarray, box) -> tuple[int, ...]:
    """A square around every point MediaPipe saw in these frames, with room above for the racket
    and the ball, so the key moments and the slow motion show the player and not the court;
    `box` when it saw none."""
    seen = keypoints[..., 3] >= 0.5  # NaN compares False
    if not seen.any():
        return tuple(box)
    x, y = keypoints[..., 0][seen], keypoints[..., 1][seen]
    tall = y.max() - y.min()
    top, bottom = y.min() - 0.45 * tall, y.max() + 0.1 * tall
    side = max(bottom - top, x.max() - x.min() + 0.4 * tall)
    middle = (x.min() + x.max()) / 2
    return tuple(
        int(v) for v in (max(middle - side / 2, 0), max(top, 0), middle + side / 2, bottom)
    )


def drawn(frame: np.ndarray, keypoints: np.ndarray, orange: list[list[str]], box) -> np.ndarray:
    """The frame with the skeleton, the chains of landmarks in `orange` thicker and in orange,
    cropped to the player."""
    out = pose.draw(frame, keypoints)
    thickness = max(4, round(frame.shape[0] / 150))
    for chain in orange:
        joints = [keypoints[pose.LANDMARKS.index(name)] for name in chain]
        points = [tuple(int(v) for v in p[:2]) if p[3] >= 0.5 else None for p in joints]  # NaN: no
        for a, b in pairwise(points):
            if a and b:
                cv2.line(out, a, b, (0, 140, 255), thickness, cv2.LINE_AA)
    x0, y0, x1, y1 = box
    return resize(out[max(y0, 0) : y1, max(x0, 0) : x1], IMAGE_SIDE)


def render(path, poses: dict, answer: dict, out: Path):
    """Key moment images and the slow motion from the window start to 0.5 s after contact. Each
    key moment has its part of the body in orange; each frame of the slow motion is labeled with
    its time from the contact shown and the latest key moment, with that moment's part in orange."""
    fps, keypoints, side = poses["fps"], poses["keypoints"], answer["tossing_side"]
    frames = moments(keypoints, fps, answer)
    first = max(answer["contact"] - round(dataset.BEFORE / dataset.FPS * fps), 0)
    last = answer["contact"] + round(dataset.AFTER / dataset.FPS * fps)
    box, images = close_up(keypoints[first : last + 1], poses["box"]), {}

    def labeled():
        latest = None
        for index, frame in video.iter_frames(path):
            if index > last:
                break
            if index < first:
                continue
            past = [(at, name) for name, at in frames.items() if at <= index]
            latest = max(past)[1] if past else None
            image = drawn(frame, keypoints[index], chains(latest, side), box)
            for name, at in frames.items():
                if at == index:
                    images[name] = (image if name == latest else
                                    drawn(frame, keypoints[index], chains(name, side), box))  # fmt: skip
            text = f"{(index - frames['contact']) / fps:+.2f} s"
            if latest:  # OpenCV's font has no accents
                name = unicodedata.normalize("NFD", MOMENTS[latest][0])
                text += "  " + name.encode("ascii", "ignore").decode()
            yield label(image, text, 0.045)

    video.write_video(out, labeled(), fps / CONFIG["app"]["slowdown"])
    return {n: images[n] for n in frames if n in images}


def run_analysis(video_path, progress) -> dict:
    """Everything that takes time. Returns {"retake": reason}, {"error": message} or the result."""
    start = time.perf_counter()
    try:
        progress(0.1, desc="Paso 1 de 4: revisando el video… (unos 10 s en total)")
        check_video(video.probe(video_path), CONFIG["analysis"]["max_seconds"])
        progress(0.2, desc="Paso 2 de 4: buscando tu cuerpo en cada cuadro…")
        poses = pose.extract(video_path, CONFIG["pose"]["model"])
    except InsufficientEvidence as why:
        return {"retake": str(why)}
    except (ValueError, FileNotFoundError):
        return {"error": "No se pudo leer el video. Sube un archivo .mp4 o .mov de un solo saque."}
    if np.isnan(poses["keypoints"][:, 0, 0]).mean() > 1 - MIN_FOUND:
        return {"retake": "No encontramos a una persona en la mayor parte del video. Graba de lado, "
                          "con todo tu cuerpo dentro del cuadro."}  # fmt: skip
    progress(0.7, desc="Paso 3 de 4: midiendo tu saque…")
    try:
        answer = model.predict(MODEL, poses["keypoints"], poses["fps"])
    except ValueError:
        return {"retake": "No vemos el lanzamiento de la pelota: graba el saque completo, con el "
                          "brazo que lanza y la raqueta arriba dentro del cuadro."}  # fmt: skip
    if answer["toss_seconds"] > SLOW_MOTION:
        return {"retake": "Tu video parece en cámara lenta: del lanzamiento al golpe pasan "
                          f"{answer['toss_seconds']:.1f} s y en un saque real pasa cerca de 1 s. "
                          "Grábalo a velocidad normal, sin el modo Cámara lenta."}  # fmt: skip
    answer["view"] = "side" if answer["shoulders"] >= model.MIN_SHOULDERS else "behind"
    if answer["seen"] < MIN_SEEN:
        return {"retake": "No alcanzamos a ver bien tus brazos cuando le pegas a la pelota. Graba "
                          "de lado, con más luz y sin que nada tape el brazo."}  # fmt: skip
    x, mask = dataset.window(poses["keypoints"], poses["fps"], answer["contact"])
    answer["judgeable"] = float(gate.probability(GATE, x[None], mask[None])[0])
    if answer["judgeable"] < GATE["threshold"] or not gate.tossed(x):
        return {"retake": "No vemos un saque que podamos juzgar. Graba de lado, con raqueta y "
                          "pelota, el saque completo: lanzamiento, golpe y aterrizaje."}  # fmt: skip
    values = body.measures(x[None], mask[None], audited=True)
    answer["toss_height"] = float(body.toss_height(x[None], mask[None])[0])
    answer["body"] = {aspect: float(values[aspect][0]) for aspect in BODY_TEXT}
    answer["body"] |= {aspect: float(v[0]) for aspect, v in body.free(x[None], mask[None]).items()}
    # Where the body measures read the knees and contact, in frames of the window from its contact
    answer["frames"] = {name: int(frame[0]) - dataset.BEFORE
                        for name, frame in body.instants(x[None], mask[None]).items()}  # fmt: skip
    answer["needs_work"] = {}
    for aspect, row in POINTS.items():
        if row["source"] == "model" and aspect != "toss":
            m3 = BODY[row["model"]]
            o, k = (
                body.oriented(x[None], mask[None], m3["at_reach"])[0],
                m3["aspects"].index(aspect),
            )
            seeds = [float(body.probabilities(n, o, m3)[0, k]) for n in m3["networks"]]
            answer["needs_work"][aspect] = {"probability": float(np.mean(seeds)),
                                            "seeds": np.round(seeds, 4).tolist()}  # fmt: skip
    answer["legs_seen"] = float(mask[:, body.LOWER].mean())  # share of leg points MediaPipe saw
    answer["landing_seen"] = bool(mask[dataset.BEFORE + 1 :].any(1).all())  # the video goes on
    progress(0.85, desc="Paso 4 de 4: preparando la cámara lenta…")
    slow = OUTPUT_DIR / f"slow-{time.time_ns()}.mp4"
    images = render(video_path, poses, answer, slow)
    return {"answer": answer, "images": images, "slow": str(slow),
            "seconds": time.perf_counter() - start}  # fmt: skip


def cache_folder(video_path) -> Path:
    """One folder per video content, model weights, pose model and ANSWER."""
    digest = hashlib.sha256(Path(video_path).read_bytes())
    digest.update(WEIGHTS + BODY_WEIGHTS)
    digest.update(f"|{MODEL['threshold']}|{CONFIG['pose']['model']}|{ANSWER}".encode())
    return CACHE_DIR / digest.hexdigest()[:16]


def analysis(video_path, progress) -> dict:
    """run_analysis; for a demo video the answer is saved once and then shown at once."""
    folder = cache_folder(video_path) if DEMO_FOLDERS else None
    if folder not in DEMO_FOLDERS:
        return run_analysis(video_path, progress)
    if (folder / "result.json").exists():
        result = json.loads((folder / "result.json").read_text())
        if "answer" in result:
            result["images"] = {n: cv2.imread(str(folder / f"{n}.jpg")) for n in result["moments"]}
            result["slow"] = str(folder / "slow.mp4")
        return {**result, "cached": True}

    result = run_analysis(video_path, progress)
    if "error" in result:  # failures are not saved: the next try may work
        return result
    folder.mkdir(parents=True, exist_ok=True)
    saved = {k: v for k, v in result.items() if k not in ("images", "slow")}
    if "answer" in result:
        for name, image in result["images"].items():
            cv2.imwrite(str(folder / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        shutil.copy(result["slow"], folder / "slow.mp4")
        saved["moments"] = list(result["images"])
    (folder / "result.json").write_text(json.dumps(saved, ensure_ascii=False))  # written last
    return result


def prepare_demo():
    """Analyze each demo video once (or load its saved answer) before the app opens."""
    for n, path in enumerate(DEMO_VIDEOS, 1):
        DEMO_FOLDERS.add(cache_folder(path))
        result = analysis(path, lambda *args, **kwargs: None)
        answer = result.get("answer")
        text = (f"P = {answer['probability']:.2f}" if answer
                else result.get("retake") or result["error"])  # fmt: skip
        print(f"Demo {n}/{len(DEMO_VIDEOS)}: {path.name}: {text}", flush=True)
