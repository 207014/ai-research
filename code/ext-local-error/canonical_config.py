"""Single explicit canonical config loader for all acceptance tools."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "tools" / "canonical.json"


def canonical() -> dict:
    return json.loads(PATH.read_text(encoding="utf-8-sig"))



