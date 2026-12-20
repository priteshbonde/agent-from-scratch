"""The answer key for eval tasks 21-23 must match the files in workspace/incidents-big/.

An eval with a wrong answer key is worse than no eval: it marks right answers
as wrong and you "fix" an agent that wasn't broken. So the key is checked by
plain Python, for free, every time the tests run.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from make_big_incidents import COUNT, OUT, answer_key  # noqa: E402


def big_tasks() -> dict[int, dict]:
    tasks = [json.loads(line) for line in (ROOT / "evals" / "tasks.jsonl").read_text().splitlines() if line.strip()]
    return {t["id"]: t for t in tasks if "big" in t.get("tags", [])}


def test_big_folder_has_every_report():
    assert len(list(OUT.glob("INC-*.md"))) == COUNT, "run: python scripts/make_big_incidents.py"


def test_answer_key_matches_the_files():
    key = answer_key(OUT)
    tasks = big_tasks()
    assert tasks[21]["expected"] == [key["top_service"], str(key["top_service_minutes"])]
    assert tasks[22]["expected"] == str(key["sev1"])
    assert tasks[23]["expected"] == key["top_resolver"]


def test_winners_are_not_ties():
    key = answer_key(OUT)
    assert key["top_service_minutes"] > key["second_service_minutes"]
    assert key["top_resolver_count"] > key["second_resolver_count"]
