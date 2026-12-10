import json
from types import SimpleNamespace

import pytest

from app import coach

ATTEMPT = {"time": "10:41", "category": "no_clear_problem", "probability": 0.7,
           "drill_id": "high_reach", "points": ["arm_at_contact"],
           "parts": {"arm_at_contact": "improve", "trunk": "outside"}}  # fmt: skip


class Client:
    """Stands in for anthropic.Anthropic: keeps the request, returns `answer` as Claude's text."""

    def __init__(self, answer, stop="end_turn"):
        self.messages, self.answer, self.stop = self, answer, stop

    def create(self, **request):
        self.request = request
        text = SimpleNamespace(type="text", text=json.dumps(self.answer))
        return SimpleNamespace(stop_reason=self.stop, content=[text])


def test_the_coach_sends_counts_only_and_answers_with_drills_of_the_list():
    old = {k: v for k, v in ATTEMPT.items() if k != "parts"}  # saved before Dec 10
    assert coach.facts([[old]])[0]["distinto_a_profesionales"] == {}
    client = Client(
        {"progress": "Igual que antes.", "plan": "1. Alcanzar.", "drills": ["high_reach"]}
    )
    today = [ATTEMPT, ATTEMPT | {"points": [], "parts": {}}]
    assert coach.plan([[ATTEMPT], today], client)["drills"] == ["high_reach"]
    sent = client.request["messages"][0]["content"]
    assert json.loads(sent)["sesiones"][1] == {
        "saques": 2, "puntos": {"Brazo al impacto": 1},
        "distinto_a_profesionales": {"Cuerpo hacia la cancha": 1}}  # fmt: skip
    assert "10:41" not in sent and "high_reach" in sent  # no time; the drills of the list


@pytest.mark.parametrize("answer, stop", [
    ({"progress": "x", "plan": "y", "drills": ["sprints"]}, "end_turn"),  # a drill not in the list
    ({"progress": "x", "plan": "y", "drills": []}, "end_turn"),
    ({"progress": "x", "plan": "y", "drills": ["high_reach"]}, "max_tokens"),
])  # fmt: skip
def test_the_coach_refuses_an_answer_off_the_schema(answer, stop):
    with pytest.raises(ValueError):
        coach.plan([[ATTEMPT]], Client(answer, stop))
