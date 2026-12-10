"""Optional coach in the cloud: a practice plan in Spanish that Claude writes from the counts of
today's session and of the player's last sessions.

    uv run --env-file .env --group claude python -m app.session <video> --player ea --coach

Off unless asked, because everything else in the app runs on the Mac. Only counts leave it: per
session, the serves analyzed, in how many each point came up and in how many each part of the
serve measured unlike the professionals, plus the drills of drills.yaml. No video, image, player ID or date. Needs
ANTHROPIC_API_KEY. The plan may only name drills of drills.yaml and is checked as core.llm checks
the local model's answers; when the call fails, the app's own summary stands.
"""

import json
from collections import Counter

from app.service import ASPECTS, DRILLS
from core.llm import validate

MODEL = "claude-opus-5-5"
SCHEMA = {
    "type": "object",
    "properties": {
        "progress": {"type": "string"},
        "plan": {"type": "string"},
        "drills": {"type": "array", "items": {"type": "string", "enum": sorted(DRILLS)}},
    },
    "required": ["progress", "plan", "drills"],
    "additionalProperties": False,
}
SYSTEM = """You are a tennis coach writing to an amateur player about their serve. You get the \
player's practice sessions, oldest first, as a serve-analysis app counted them: how many serves it \
analyzed, in how many of them each part of the serve needed work (a point, with a drill), and in \
how many each part measured unlike the professionals' serves (an observation, no drill). The last \
session is today's. You also get the drills the app has.

Write in Spanish, to "tú", short and plain, for someone who reads no statistics:
- progress: one or two sentences on what changed from the earlier sessions to today; with only \
one session, what today showed.
- plan: the next practice in 3 to 5 short numbered steps, using only the given drills, the point \
that came up most first. An observation may only be named as something to watch.
- drills: the ids of the drills the plan uses, in order.

Do not invent drills, diagnoses or parts of the serve the app did not count. The app can be \
wrong: say what the app saw, not what the player does."""


def facts(sessions: list[list[dict]]) -> list[dict]:
    """What is sent of each session (its attempts, app.api.to_json "record"): counts only. An
    attempt saved before Dec 10 has no parts."""
    out = []
    for attempts in sessions:
        said = Counter(point for a in attempts for point in a["points"])
        away = Counter(part for a in attempts for part, status in a.get("parts", {}).items()
                       if status == "outside")  # fmt: skip
        out.append({"saques": len(attempts),
                    "puntos": {ASPECTS[p][0]: n for p, n in said.most_common()},
                    "distinto_a_profesionales": {ASPECTS[p][0]: n for p, n in away.most_common()}})  # fmt: skip
    return out


def plan(sessions: list[list[dict]], client=None) -> dict:
    """{"progress", "plan", "drills"} for the attempts of each session, today's last. Raises when
    the call fails or the answer breaks SCHEMA."""
    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    drills = [{"id": d["id"], "nombre": d["name"], "instrucciones": d["instructions"]}
              for d in DRILLS.values()]  # fmt: skip
    question = json.dumps({"sesiones": facts(sessions), "ejercicios": drills}, ensure_ascii=False)
    response = client.messages.create(
        model=MODEL,
        max_tokens=8000,
        system=SYSTEM,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": question}],
    )
    if response.stop_reason != "end_turn":
        raise ValueError(f"Claude stopped with {response.stop_reason}")
    data = json.loads(next(block.text for block in response.content if block.type == "text"))
    validate(data, SCHEMA)
    if not data["drills"]:
        raise ValueError("Claude chose no drill")
    return data
