"""The web app's API with the analysis replaced by a fixed answer."""

import importlib
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

# What eval/body.py --levels may write: the tossing arm by the app's model, the legs by an
# exploratory body model, the landing by one on trial, the arm at contact by its measure against
# the professionals' range, and the racket drop next to the professionals' with no point
POINTS = {
    "toss": {"level": "value", "source": "model", "model": "m1e", "precision": "0.2",
             "pros_rate": "0.0", "described": ""},
    "legs": {"level": "exploratory", "source": "model", "model": "mx", "precision": "0.7",
             "pros_rate": "0.0", "new_player": "0.585", "described": "", "pros_median": "-0.30",
             "pros_p90": "-0.11"},
    "racket_drop": {"level": "", "source": "", "described": "yes", "precision": "0.49",
                    "pros_median": "-0.21", "pros_p90": "-0.08"},
    "arm_at_contact": {"level": "measure", "source": "measure", "model": "", "threshold": "-0.89",
                       "scale": "0.17", "precision": "0.98", "pros_rate": "0.08",
                       "described": "yes", "pros_median": "-1.02", "pros_p90": "-0.89"},
    "landing": {"level": "trial", "source": "model", "model": "mx", "precision": "0.73",
                "pros_rate": "0.07", "described": "", "pros_median": "-0.46",
                "pros_p90": "-0.26"},
    # What eval/phases.py may write to free.csv, as app.service reads it: no level, no precision
    "trunk": {"level": "", "source": "", "model": "", "precision": "", "described": "yes",
              "pros_median": "-0.44", "pros_p90": "-0.39"},
}  # fmt: skip


@pytest.fixture(scope="module")
def api():
    return importlib.import_module("app.api")


@pytest.fixture(autouse=True)
def uploads(api, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr(api, "TRAINED_ON", (tmp_path / "raw",))
    return tmp_path / "uploads"


def upload(client, name="a.mov", content=b"video"):
    """An uploaded video, with the consent the page sends."""
    video = {"file": (name, content)}
    return client.post("/api/analyze", files=video, data={"consent": "2026-11-21"}).json()["job"]


@pytest.fixture(autouse=True)
def levels(monkeypatch):
    service = importlib.import_module("app.service")
    monkeypatch.setattr(service, "POINTS", POINTS)
    monkeypatch.setattr(service, "BODY", {"mx": {"thresholds": {"landing": 0.5, "legs": 0.5}}})


def answer(probability=0.64, seeds=(0.6, 0.62, 0.66, 0.64, 0.7), landing=0.8, reach=0.57,
           legs_seen=1.0, advance=0.1, legs=0.2, view="side", lean=0.1):  # fmt: skip
    fall = np.zeros((4, 8))  # the app model's parts (M1e: elbows and wrists)
    fall[1, 4] = 0.05  # tossing wrist, from 0.53 s before contact
    return {"probability": probability, "seeds": list(seeds), "threshold": 0.2,
            "drops_early": probability >= 0.2, "tossing_side": "left", "drop_seconds": 0.4,
            "seen": 0.95, "contact": 90, "occlusion": fall.tolist(), "toss_height": 0.4,
            "body": {"legs": -0.3, "racket_drop": -0.02, "arm_at_contact": -reach, "landing": -advance,
                     "trunk": -lean},
            "needs_work": {"landing": {"probability": landing, "seeds": [landing] * 5},
                           "legs": {"probability": legs, "seeds": [legs] * 5}},
            "legs_seen": legs_seen, "landing_seen": True, "view": view}  # fmt: skip


def analyzed(api, monkeypatch, tmp_path, **changed) -> dict:
    """The page's result for an uploaded video whose analysis gives answer(**changed)."""
    slow = tmp_path / "slow.mp4"
    slow.write_bytes(b"mp4")
    images = {"contact": np.zeros((40, 30, 3), np.uint8)}
    monkeypatch.setattr(api, "analysis", lambda path, progress: {
        "answer": answer(**changed), "images": images, "slow": str(slow), "seconds": 4})  # fmt: skip
    client = TestClient(api.app)
    job = upload(client)
    return wait(client, job)["result"]


def wait(client, job):
    for _ in range(100):
        state = client.get(f"/api/jobs/{job}").json()
        if state["status"] == "done":
            return state
        time.sleep(0.02)
    raise TimeoutError(job)


def test_an_uploaded_video_gives_the_points_its_moments_and_slow_motion(api, monkeypatch, tmp_path):
    slow = tmp_path / "slow.mp4"
    slow.write_bytes(b"mp4")
    images = {m: np.zeros((40, 30, 3), np.uint8) for m in ("bend", "arm_down", "contact")}

    def analysis(path, progress):
        progress(0.7, desc="Paso 3 de 4: midiendo tu saque…")
        return {"answer": answer(), "images": images, "slow": str(slow), "seconds": 4.04}

    monkeypatch.setattr(api, "analysis", analysis)
    client = TestClient(api.app)
    job = upload(client)
    result = wait(client, job)["result"]
    assert result["kind"] == "feedback" and result["seconds"] == 4.0
    assert result["title"] == "A mejorar: brazo al impacto, aterrizaje y brazo que lanza"
    # The point that was right most often on validation first, whatever its level
    assert [(p["aspect"], p["level_label"], p["precision"]) for p in result["points"]] == [
        ("arm_at_contact", "Medida frente a profesionales", 0.98),
        ("landing", "Modelo en prueba", 0.73), ("toss", "Modelo elegido por valor", 0.2)]  # fmt: skip
    arm, landing, toss = result["points"]
    assert arm["drill"]["name"] == "Alcanzar el punto más alto"
    # What the player reads has no numbers: what the app saw, what to aim for, how far to trust it
    assert arm["seen"].startswith("Le pegas a la pelota más abajo de lo que alcanzas")
    assert arm["goal"].startswith("Lo ideal: el brazo estirado")
    assert landing["seen"] == "Después de pegarle avanzas poco: caes casi en el mismo lugar."
    assert toss["seen"].startswith("Bajas muy pronto el brazo con el que lanzas la pelota")
    # The badge says in words how far to trust the point, and `trust` says what the badge means
    assert [(p["sure"], p["sure_label"]) for p in result["points"]] == [
        ("high", "Muy probable"), ("medium", "Probable"), ("low", "En duda")]  # fmt: skip
    assert arm["trust"].startswith("Cuando la app marca esto, casi siempre tiene razón. Sale de")
    assert toss["trust"] == ("Cuando la app marca esto, se equivoca más veces de las que acierta. "
                             "Tómalo como una sugerencia, no como un hecho.")  # fmt: skip
    assert not any(
        c.isdigit() for p in result["points"] for c in p["seen"] + p["goal"] + p["trust"]
    )
    # The numbers are in the technical detail of each point
    assert arm["detail"].startswith("Medida frente a profesionales. Al impacto, la muñeca de la "
                                    "raqueta llega 0.57 torsos")  # fmt: skip
    assert "5 de 5 versiones del modelo lo marcan" in landing["detail"]
    assert "baja del hombro 0.40 s antes" in toss["detail"]
    assert "En validación acertó 20% de las veces que lo marcó" in toss["detail"]
    # Every part the app looked at, in the order of the motion, the points among them
    assert [(o["aspect"], o["status"], o.get("point")) for o in result["parts"]] == [
        ("toss", "improve", 3), ("legs", "fine", None), ("racket_drop", "outside", None),
        ("arm_at_contact", "improve", 1), ("trunk", "outside", None),
        ("landing", "improve", 2)]  # fmt: skip
    toss_part, legs, drop, reach, trunk, _ = result["parts"]
    assert legs["seen"] == "Doblas las rodillas antes de subir a pegarle." and "goal" not in legs
    assert drop["seen"].startswith("Antes de subir a pegarle, tu raqueta casi no cae")
    assert drop["goal"].startswith("Lo ideal") and drop["note"].endswith("se equivoca seguido.")
    assert "note" not in reach and "measure" not in legs
    # A measure with no answers to check it against says so, and has no drill
    assert trunk["seen"].startswith("Al pegarle, tu cuerpo va casi derecho")
    assert trunk["note"].endswith("nadie lo ha revisado a ojo.")
    # The measures next to the professionals' are in the part they measure
    height, reach = toss_part["measure"], reach["measure"]
    assert not height["in_range"] and height["value"] == 0.4
    assert reach["caption"] == "Qué tan arriba le pegas a la pelota."
    assert (reach["value"], reach["pros_median"], reach["pros_floor"]) == (0.57, 1.02, 0.89)
    assert not reach["in_range"] and trunk["measure"]["pros_floor"] == 0.39
    assert [(m["id"], m["evidence"]) for m in result["moments"]] == [
        ("bend", False), ("arm_down", True), ("contact", True)]  # fmt: skip
    assert result["moments"][2]["note"] == "En naranja: el brazo de la raqueta."
    model = result["toss"]
    assert model["confidence_label"] == "alta"  # 5 of 5 seeds, 0.44 above the threshold
    assert model["reason"].endswith("muñeca (lanza) entre 0.53 y 0.27 s antes del impacto.")
    assert len(model["occlusion"]["values"]) == 4 and len(model["occlusion"]["starts"]) == 8
    assert result["record"] == result["record"] | {
        "category": "toss_arm_drops_early", "drill_id": "high_reach",
        "points": ["arm_at_contact", "landing", "toss"]}  # fmt: skip
    assert result["record"]["parts"] == {p["aspect"]: p["status"] for p in result["parts"]}
    assert client.get(result["moments"][0]["image_url"]).status_code == 200
    assert client.get(result["slow_url"]).content == b"mp4"
    assert client.get(f"/api/files/{job}/..%2Fvideo.mov").status_code == 404


def test_of_four_points_past_their_threshold_the_three_surest_are_given(api, monkeypatch, tmp_path):
    result = analyzed(api, monkeypatch, tmp_path, legs=0.9)
    assert [p["aspect"] for p in result["points"]] == ["arm_at_contact", "landing", "legs"]
    assert result["points"][2]["seen"] == "Doblas poco las rodillas antes de subir a pegarle."
    assert result["points"][2]["trust"] == (
        "Cuando la app marca esto, suele tener razón, pero no siempre. "
        "Con un jugador que la app nunca ha visto puede fallar más."
    )
    assert "Es exploratorio" in result["points"][2]["detail"]
    assert result["points"][2]["drill"]["name"] == "Carga de piernas"
    # The tossing arm is still said, among the other parts
    toss = result["parts"][0]
    assert (toss["aspect"], toss["status_label"], toss.get("point")) == ("toss", "A mejorar", None)
    assert toss["note"].startswith("También lo marcamos, pero damos 3 puntos como máximo")


def test_a_fine_tossing_arm_is_one_more_part_looked_at(api, monkeypatch, tmp_path):
    result = analyzed(api, monkeypatch, tmp_path, probability=0.1, seeds=(0.1,) * 5, advance=-0.11)
    assert result["title"] == "A mejorar: brazo al impacto y aterrizaje"
    assert result["points"][1]["seen"] == (
        "Después de pegarle te vas hacia atrás en vez de entrar a la cancha."
    )
    assert "la cadera retrocede 0.11 torsos" in result["points"][1]["detail"]
    assert result["drill"]["name"] == "Alcanzar el punto más alto"
    toss = result["parts"][0]
    assert (toss["aspect"], toss["status_label"]) == ("toss", "Sin problema")
    assert toss["seen"].startswith("Mantienes arriba el brazo con el que lanzas la pelota")
    assert result["record"] == result["record"] | {"category": "no_clear_problem",
                                                   "drill_id": "high_reach"}  # fmt: skip
    # The legs unseen: nothing is said about them or the landing
    unseen = analyzed(api, monkeypatch, tmp_path, probability=0.1, seeds=(0.1,) * 5, legs_seen=0.4)
    assert [p["aspect"] for p in unseen["points"]] == ["arm_at_contact"]
    assert {o["aspect"]: o["status"] for o in unseen["parts"]} == {
        "toss": "fine", "legs": "unseen", "racket_drop": "outside", "arm_at_contact": "improve",
        "trunk": "outside", "landing": "unseen"}  # fmt: skip


def test_from_behind_the_legs_and_landing_are_not_said_and_the_arm_is_at_most_medium(
    api, monkeypatch, tmp_path
):
    result = analyzed(api, monkeypatch, tmp_path, legs=0.9, view="behind")
    assert [p["aspect"] for p in result["points"]] == ["arm_at_contact", "toss"]
    others = {o["aspect"]: o for o in result["parts"] if "point" not in o}
    assert {a: o["status"] for a, o in others.items()} == {
        "legs": "unseen", "racket_drop": "outside", "trunk": "unseen", "landing": "unseen"}  # fmt: skip
    assert others["landing"]["seen"] == "Desde atrás no lo medimos: graba de lado para verlo."
    assert "measure" not in others["trunk"]  # an unseen part shows no measure
    assert result["toss"]["confidence_label"] == "media"  # "alta" from the side (first test)
    assert result["toss"]["certainty"].endswith("encuentra desde esa vista.")
    assert result["points"][1]["detail"].endswith("encuentra desde esa vista.")


def test_a_serve_in_slow_motion_is_recorded_again(monkeypatch):
    service = importlib.import_module("app.service")
    keypoints = np.zeros((300, 33, 4), np.float32)
    monkeypatch.setattr(service, "check_video", lambda info, seconds: None)
    monkeypatch.setattr(service.video, "probe", lambda path: None)
    monkeypatch.setattr(service.pose, "extract", lambda path, name: {"keypoints": keypoints,
                                                                     "fps": 30.0})  # fmt: skip
    monkeypatch.setattr(service.model, "predict", lambda m, k, fps: {**answer(), "shoulders": 0.6,
                                                                     "toss_seconds": 3.1})  # fmt: skip
    result = service.run_analysis("serve.mov", lambda *a, **k: None)
    assert result["retake"].startswith("Tu video parece en cámara lenta: del lanzamiento al golpe "
                                       "pasan 3.1 s")  # fmt: skip


def test_hips_that_do_not_go_down_are_said_in_words():
    service = importlib.import_module("app.service")
    still = {"body": {"legs": 0.04}}  # the hips stay above where they stood
    assert service.described("legs", "improve", still) == (
        "Casi no doblas las rodillas antes de subir a pegarle."
    )
    assert service.measured("legs", still)[0] == (
        "Antes del salto, la cadera no baja: queda 0.04 torsos más arriba que al empezar."
    )


def test_nothing_past_its_threshold_is_no_clear_problem(api, monkeypatch, tmp_path):
    result = analyzed(api, monkeypatch, tmp_path, probability=0.1, seeds=(0.1,) * 5, landing=0.2,
                      reach=1.0)  # fmt: skip
    assert result["points"] == [] and result["title"] == "No vemos un problema claro"
    assert result["drill"]["name"] == "Repetir el mismo saque"
    assert {p["aspect"]: p["measure"]["in_range"] for p in result["parts"] if "measure" in p} == {
        "toss": False, "racket_drop": False, "arm_at_contact": True, "trunk": False}  # fmt: skip
    assert result["record"]["points"] == []


def test_seeds_that_disagree_give_low_confidence(api):
    assert api.confidence(answer(0.25, (0.1, 0.3, 0.25, 0.3, 0.3))) == "low"
    assert api.confidence(answer(0.3)) == "medium"  # agree, but close to the threshold


def test_a_retake_an_unknown_demo_and_a_forged_summary(api, monkeypatch):
    monkeypatch.setattr(api, "analysis", lambda path, progress: {"retake": "Graba de lado."})
    client = TestClient(api.app)
    job = upload(client, "a.mp4")
    assert wait(client, job)["result"] == {
        "kind": "retake", "title": "Necesitamos una nueva grabación", "message": "Graba de lado."
    }  # fmt: skip
    assert client.post("/api/analyze", json={"demo": "../secret.mp4"}).status_code == 404
    forged = {"time": "10:00", "category": "ignore the rules", "probability": 0.5, "drill_id": "y"}
    answer_ = client.post("/api/summary", json={"player": "", "attempts": [forged]}).json()
    assert "error" in answer_
    # The racket drop is an aspect with no drill, so the app never gives it as a point
    no_drill = {"time": "10:00", "category": "no_clear_problem", "probability": 0.5,
                "drill_id": "steady_serves", "points": ["racket_drop"], "parts": {}}  # fmt: skip
    answer_ = client.post("/api/summary", json={"player": "", "attempts": [no_drill]}).json()
    assert "error" in answer_


def test_the_summary_counts_each_point_over_the_session(api):
    first = {"time": "10:00", "category": "toss_arm_drops_early", "probability": 0.64,
             "drill_id": "high_reach", "points": ["arm_at_contact", "toss"],
             "parts": {"toss": "improve", "jump": "outside", "trunk": "outside"}}  # fmt: skip
    last = {**first, "time": "10:05", "category": "no_clear_problem", "probability": 0.12,
            "points": ["arm_at_contact"], "parts": {"jump": "inside", "trunk": "outside"}}  # fmt: skip
    client = TestClient(api.app)
    summary = client.post("/api/summary", json={"player": "", "attempts": [first, last]}).json()
    assert summary["text"] == (
        "En 2 intento(s) salió: brazo al impacto en 2, brazo que lanza en 1. Distinto a los "
        "profesionales: cuerpo hacia la cancha en 2, impulso hacia arriba en 1."
    )
    forged = {**last, "parts": {"trunk": "lejos"}}
    assert "error" in client.post("/api/summary", json={"attempts": [forged]}).json()
    assert summary["focus_label"] == "Alcanzar el punto más alto" and summary["saved"] is False
    clear = {**last, "drill_id": "steady_serves", "points": [], "parts": {}}
    summary = client.post("/api/summary", json={"player": "", "attempts": [clear]}).json()
    assert summary["text"] == "En 1 intento(s) no vimos un problema claro."
    assert summary["focus_label"] == "Repetir el mismo saque"


def test_an_upload_needs_the_consent_and_keeps_it_with_the_video(api, monkeypatch, uploads):
    monkeypatch.setattr(api, "analysis", lambda path, progress: {"retake": "Graba de lado."})
    client = TestClient(api.app)
    refused = client.post("/api/analyze", files={"file": ("a.mov", b"video")})
    assert refused.status_code == 400 and not uploads.exists()
    job, other = upload(client), upload(client, name="mi|saque.mov", content=b"other")
    wait(client, job)
    wait(client, other)
    kept = uploads / "untrained" / job
    assert (kept / f"up{job}.mov").read_bytes() == b"video"
    assert json.loads((kept / "consent.json").read_text())["version"] == "2026-11-21"
    log = (uploads / "log.md").read_text()
    assert log.startswith("# Videos subidos") and log.count("| subido |") == 2
    assert f"| {job} | subido | a.mov, 0.0 MB, consentimiento 2026-11-21 |" in log
    assert f"| {other} | subido | mi_saque.mov," in log  # the visitor's name cannot break the table


def test_a_repeated_video_is_analyzed_but_not_kept_again(api, monkeypatch, uploads, tmp_path):
    seen = []

    def analysis(path, progress):
        seen.append(path)
        return {"retake": "Graba de lado."}

    monkeypatch.setattr(api, "analysis", analysis)
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "jc-s1.mp4").write_bytes(b"trained")
    client = TestClient(api.app)
    first, again, trained = upload(client), upload(client), upload(client, content=b"trained")
    for job in (first, again, trained):
        assert wait(client, job)["result"]["kind"] == "retake"
    assert len(seen) == 3 and sorted(p.name for p in (uploads / "untrained").iterdir()) == [first]
    log = (uploads / "log.md").read_text()
    assert f"| {again} | repetido | a.mov," in log and f"igual a up{first}.mov |" in log
    assert f"| {trained} | repetido |" in log and log.rstrip().endswith("igual a jc-s1.mp4 |")


def test_a_full_queue_refuses_new_videos(api, monkeypatch):
    monkeypatch.setattr(api, "JOBS", {str(n): {"status": "queued"} for n in range(api.MAX_WAITING)})
    refused = TestClient(api.app).post("/api/analyze", json={"demo": "jc-s15.mp4"})
    assert refused.status_code == 503 and "espera" in refused.json()["detail"]
