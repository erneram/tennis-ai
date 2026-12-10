"""Serve Lab web app: the API the React frontend in web/ calls, and the built frontend.

uv run python -m app.api [--demo]     # http://127.0.0.1:7860 (build web/ first: npm run build)

An analysis runs in a background thread; the page polls its job for progress and the result.
An uploaded video is kept in data/uploads/untrained/<job>/up<job>.<ext> with the consent the
visitor accepted on the page (consent.json: its version and when), so it can be used to train the
models, and a line in data/uploads/log.md; the page asks first. What happens to it next, and how to
delete it: docs/videos-subidos.md.
"""

import filecmp
import json
import re
import shutil
import threading
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile

from app.service import (
    ASPECTS,
    BODY,
    CONFIDENCE,
    DEMO_VIDEOS,
    DRILLS,
    MODEL,
    MOMENTS,
    ORANGE,
    OUTPUT_DIR,
    PARTS,
    RECORDING_TIPS,
    STATES,
    UNCHECKED,
    analysis,
    certainty,
    confidence,
    parts,
    points,
    prepare_demo,
    reason,
)
from core import ROOT, history
from strokes.serve import baseline, model

MAX_BYTES = 200 * 1024 * 1024
MAX_WAITING = 3  # analyses queued or running; past it a public URL refuses new videos
FILES = {f"{m}.jpg" for m in MOMENTS} | {"slow.mp4"}  # what a job folder may serve
WEB_DIST = ROOT / "web" / "dist"
UPLOADS = ROOT / "data" / "uploads"  # visitors' videos, with their consent; ignored by Git
TRAINED_ON = (ROOT / "data" / "raw", ROOT / "data" / "demo")  # an upload equal to one is not kept
LOG_HEADER = """# Videos subidos

Un renglón por evento, del más viejo al más nuevo. `subido` y `repetido` (igual a un video ya
guardado: se analiza pero no se guarda) los escribe la app; `entrenado`, `sin usar` y `borrado`,
quien sigue docs/videos-subidos.md.

| fecha (UTC) | video | evento | detalle |
|---|---|---|---|
"""

app = FastAPI(title="Serve Lab", docs_url=None, redoc_url=None, openapi_url=None)
JOBS: dict[str, dict] = {}
MODEL_LOCK = threading.Lock()  # one analysis at a time: MediaPipe uses every core


@app.get("/api/config")
def config():
    demo = [{"id": p.name, "kind": "pro" if p.stem.startswith("pro") else "amateur",
             "label": ("Profesional" if p.stem.startswith("pro") else "Amateur") + f" · {p.stem}",
             "video_url": f"/api/demo/{p.name}"} for p in DEMO_VIDEOS]  # fmt: skip
    tips = [line[2:] for line in RECORDING_TIPS.splitlines() if line.startswith("- ")]
    models = " + ".join(name.upper() for name in [MODEL["name"], *sorted(BODY)])
    return {"model": f"MediaPipe + {models}", "version": "modelos propios", "demo": demo,
            "tips": tips}  # fmt: skip


@app.get("/api/demo/{name}")
def demo_video(name: str):
    path = next((p for p in DEMO_VIDEOS if p.name == name), None)
    if path is None:
        raise HTTPException(404)
    return FileResponse(path)


@app.post("/api/analyze")
async def analyze(request: Request):
    """Multipart `file` (a visitor's video) or JSON {"demo": name}. Returns the job to poll."""
    if sum(state["status"] != "done" for state in list(JOBS.values())) >= MAX_WAITING:
        raise HTTPException(503, "Hay varios videos en espera. Intenta otra vez en un minuto.")
    job = uuid.uuid4().hex[:12]
    folder = OUTPUT_DIR / job
    if request.headers.get("content-type", "").startswith("multipart/"):
        form = await request.form()
        upload, consent = form.get("file"), form.get("consent")
        if not isinstance(upload, UploadFile):
            raise HTTPException(400, "Falta el video.")
        if not isinstance(consent, str) or not consent.strip():
            raise HTTPException(400, "Falta aceptar el uso del video.")
        if (upload.size or 0) > MAX_BYTES:
            raise HTTPException(413, "El video pesa más de 200 MB: graba un solo saque.")
        suffix = Path(upload.filename or "").suffix.lower()
        folder.mkdir()
        path = folder / f"up{job}{suffix if suffix in ('.mp4', '.mov', '.m4v') else '.mp4'}"
        with path.open("wb") as out:
            shutil.copyfileobj(upload.file, out)
        accepted = {"version": consent.strip()[:40],
                    "accepted_at": datetime.now(UTC).isoformat(timespec="seconds")}  # fmt: skip
        same = copy_of(path)
        if same is None:
            kept = UPLOADS / "untrained" / job
            kept.mkdir(parents=True)
            (kept / "consent.json").write_text(json.dumps(accepted))
            path = Path(shutil.move(path, kept / path.name))
        log_upload(job, accepted, upload.filename, path.stat().st_size, same)
    else:
        try:
            body = await request.json()
        except ValueError:
            body = None
        name = body.get("demo") if isinstance(body, dict) else None
        path = next((p for p in DEMO_VIDEOS if p.name == name), None)
        if path is None:
            raise HTTPException(404, "Ese video de la demo no existe.")
        folder.mkdir()
    JOBS[job] = {"status": "queued", "step": 0, "progress": 0.0, "message": "En espera…"}
    threading.Thread(target=run_job, args=(job, path), daemon=True).start()
    return {"job": job}


def copy_of(path: Path) -> Path | None:
    """A video already kept (data/uploads) or trained on with the same bytes as the upload."""
    size = path.stat().st_size
    for other in (p for folder in (UPLOADS, *TRAINED_ON) for p in folder.rglob("*")):
        same_size = other.is_file() and other.stat().st_size == size
        if same_size and filecmp.cmp(other, path, shallow=False):
            return other
    return None


def log_upload(job: str, accepted: dict, name: str | None, size: int, same: Path | None):
    """A line in data/uploads/log.md for the uploaded video: what the visitor sent, a table cell."""

    def cell(text):
        return re.sub(r"[^\w. -]", "_", text or "")[:80]

    with (UPLOADS / "log.md").open("a") as log:
        if log.tell() == 0:
            log.write(LOG_HEADER)
        event, also = ("repetido", f", igual a {same.name}") if same else ("subido", "")
        log.write(f"| {accepted['accepted_at']} | {job} | {event} | {cell(name)}, {size / 1e6:.1f} MB, "
                  f"consentimiento {cell(accepted['version'])}{also} |\n")  # fmt: skip


def run_job(job: str, path: Path):
    state = JOBS[job]

    def progress(value, desc=""):  # "Paso n de 4: …"
        step = int(desc[5]) if desc.startswith("Paso ") else state["step"]
        state.update(step=step, progress=value, message=desc)

    with MODEL_LOCK:
        state["status"] = "running"
        try:
            result = to_json(job, analysis(path, progress))
        except Exception:  # noqa: BLE001 - the page must always get an answer
            result = {"kind": "error", "title": "No pudimos analizar el video",
                      "message": "Algo falló al analizar el video. Intenta otra vez."}  # fmt: skip
    state.update(status="done", step=4, progress=1.0, message="", result=result)


@app.get("/api/jobs/{job}")
def job_state(job: str):
    if job not in JOBS:
        raise HTTPException(404)
    return dict(JOBS[job])


@app.get("/api/files/{job}/{name}")
def job_file(job: str, name: str):
    if job not in JOBS or name not in FILES:
        raise HTTPException(404)
    return FileResponse(OUTPUT_DIR / job / name)


def to_json(job: str, result: dict) -> dict:
    """The answer for the page; the key moments and slow motion are saved for /api/files."""
    if "retake" in result:
        return {"kind": "retake", "title": "Necesitamos una nueva grabación",
                "message": result["retake"]}  # fmt: skip
    if "error" in result:
        return {"kind": "error", "title": "No pudimos analizar el video",
                "message": result["error"]}  # fmt: skip
    folder = OUTPUT_DIR / job
    for name, image in result["images"].items():
        cv2.imwrite(str(folder / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    shutil.copy(result["slow"], folder / "slow.mp4")

    answer = result["answer"]
    drops = answer["drops_early"]
    category = baseline.POSITIVE if drops else baseline.NEGATIVE
    found = points(answer)
    said = [p["aspect"] for p in found]
    looked = parts(answer, found)
    status = {part["aspect"]: part["status"] for part in looked}
    drill_id = found[0]["drill_id"] if found else "steady_serves"
    drill = DRILLS[drill_id]
    level = confidence(answer)
    names = [p["label"].lower() for p in found]
    title = "No vemos un problema claro"
    if found:
        title = "A mejorar: " + " y ".join(filter(None, [", ".join(names[:-1]), names[-1]]))
    return {
        "kind": "feedback",
        "seconds": round(result["seconds"], 1),
        "cached": result.get("cached", False),
        "title": title,
        "points": [
            {k: v for k, v in point.items() if k != "drill_id"}
            | {"drill": {k: DRILLS[point["drill_id"]][k] for k in ("name", "instructions")}}
            for point in found
        ],
        "parts": looked,
        "unchecked": UNCHECKED,
        "drill": {"name": drill["name"], "instructions": drill["instructions"]},
        "moments": [
            {
                "id": name,
                "label": MOMENTS[name][0],
                "note": f"En naranja: {ORANGE[MOMENTS[name][2]]}.",
                "evidence": MOMENTS[name][1] in said,
                "image_url": f"/api/files/{job}/{name}.jpg",
            }
            for name in result["images"]
        ],
        # How the model of the tossing arm decided: its probability, seeds and occlusion map
        "toss": {
            "drops_early": drops,
            "reason": reason(answer),
            "probability": round(answer["probability"], 3),
            "threshold": round(answer["threshold"], 3),
            "seeds": answer["seeds"],
            "confidence": level,
            "confidence_label": CONFIDENCE[level],
            "certainty": certainty(answer),
            "occlusion": {
                "parts": PARTS,
                "starts": [round(model.seconds(s), 2) for s in model.STARTS],
                "values": answer["occlusion"],
            },
        },
        "slow_url": f"/api/files/{job}/slow.mp4",
        "record": history.attempt(category, answer["probability"], drill_id, said, status),
    }


def valid_attempt(attempt) -> bool:
    """Attempts come back from the page and go into the history and the summary. A point is an
    aspect the app gives a drill for; `parts` is what each part the app looked at was (STATES)."""
    return (isinstance(attempt, dict) and set(attempt) == {"time", "category", "probability",
                                                           "drill_id", "points", "parts"}
            and re.fullmatch(r"\d\d:\d\d", str(attempt["time"])) is not None
            and attempt["category"] in (baseline.POSITIVE, baseline.NEGATIVE)
            and isinstance(attempt["probability"], (int, float))
            and 0 <= attempt["probability"] <= 1
            and attempt["drill_id"] in DRILLS
            and isinstance(attempt["points"], list)
            and all(isinstance(p, str) and ASPECTS.get(p, ("", None))[1]
                    for p in attempt["points"])
            and isinstance(attempt["parts"], dict)
            and all(part in ASPECTS and status in STATES
                    for part, status in attempt["parts"].items()))  # fmt: skip


def session_summary(attempts: list[dict]) -> dict:
    """What the session showed, from the attempts alone: in how many of them each point came up,
    and each part measured unlike the professionals (attempts saved before Dec 10 have no parts),
    and the drill of the point that came up most (of the last attempt when none did)."""
    count = Counter(point for a in attempts for point in a["points"])
    away = Counter(part for a in attempts for part, status in a.get("parts", {}).items()
                   if status == "outside")  # fmt: skip
    text = f"En {len(attempts)} intento(s) "
    if count:
        text += "salió: " + ", ".join(f"{ASPECTS[point][0].lower()} en {n}"
                                      for point, n in count.most_common()) + "."  # fmt: skip
        drill = DRILLS[ASPECTS[count.most_common(1)[0][0]][1]]
    else:
        text += "no vimos un problema claro."
        drill = DRILLS[attempts[-1]["drill_id"]]
    if away:
        text += " Distinto a los profesionales: " + ", ".join(
            f"{ASPECTS[part][0].lower()} en {n}" for part, n in away.most_common()) + "."  # fmt: skip
    return {"text": text, "focus_label": drill["name"], "next_focus": drill["instructions"]}


@app.post("/api/summary")
def summary(body: dict):
    attempts, player = body.get("attempts") or [], str(body.get("player") or "").strip()
    if not attempts:
        return {"error": "Analiza al menos un intento antes de terminar la sesión."}
    if not isinstance(attempts, list) or not all(valid_attempt(a) for a in attempts):
        return {"error": "Los intentos de la sesión no son válidos. Empieza de nuevo."}
    if player:
        try:
            history.save_session(player, attempts)
        except ValueError as error:  # an invalid player ID
            return {"error": str(error)}
    return {**session_summary(attempts), "saved": bool(player)}


if WEB_DIST.exists():  # after the API routes: everything else is the page
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")


if __name__ == "__main__":
    prepare_demo()
    if not WEB_DIST.exists():
        print("Falta web/dist: cd web && npm install && npm run build", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=7860)
