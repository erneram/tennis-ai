import json
from types import SimpleNamespace

import numpy as np
import pytest

from eval import claude_label

ANSWER = {"valid": True, "drops_early": True, "sure": False, "seen": "Camera at the side."}


class Client:
    def __init__(self, answer):
        self.messages, self.answer = self, answer

    def create(self, **request):
        self.request = request
        text = SimpleNamespace(type="text", text=json.dumps(self.answer))
        return SimpleNamespace(stop_reason="end_turn", content=[text])


def test_an_answer_becomes_a_row_of_labels_csv_marked_for_review():
    client = Client(ANSWER)
    row = claude_label.row("ea-16-s01", claude_label.ask(client, np.zeros((8, 8, 3), np.uint8)))
    assert {k: row[k] for k in claude_label.COLUMNS[:6]} == {
        "video": "ea-16-s01.mp4", "player": "ea", "valid": 1, "phase": "trophy",
        "category": "toss_arm_drops_early", "drill_id": "toss_hold"}  # fmt: skip
    assert row["notes"].startswith("claude-api:") and "REVISAR" in row["notes"]
    assert client.request["messages"][0]["content"][0]["type"] == "image"


def test_a_serve_that_cannot_be_judged_has_no_category():
    row = claude_label.row("jc-s1", ANSWER | {"valid": False, "sure": True})
    assert (row["valid"], row["category"], row["drill_id"]) == (0, "", "")
    assert "REVISAR" not in row["notes"]


def test_uploaded_videos_are_refused(monkeypatch):
    monkeypatch.setattr("sys.argv", ["claude_label", "ea-16-s01", "up54d9df3483e5-s01"])
    with pytest.raises(SystemExit, match="consent"):
        claude_label.main()
