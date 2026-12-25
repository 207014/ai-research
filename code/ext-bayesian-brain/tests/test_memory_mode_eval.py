"""Tests for the last-session-only memory-mode evaluation helpers."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from run_dialogue_memory_eval import earlier_user_texts, last_session_row


def row():
    return {
        "user_id": "u",
        "sessions": [
            {"session_id": "s1", "started_at": "2027-03-01T19:40:00+08:00"},
            {"session_id": "s2", "started_at": "2027-03-05T20:10:00+08:00"},
        ],
        "events": [
            {"event_id": "e1", "session_id": "s1", "role": "user",
             "content": "稿子字数要 1500 到 1800 字"},
            {"event_id": "e2", "session_id": "s1", "role": "assistant",
             "content": "好。"},
            {"event_id": "e3", "session_id": "s2", "role": "user",
             "content": "上次说的字数要求是多少？"},
        ],
    }


def test_earlier_texts_come_only_from_older_sessions():
    texts = earlier_user_texts(row(), "s2")
    assert texts and any("1500" in text for text in texts)
    assert all("s2" not in text for text in texts)


def test_last_session_row_keeps_only_the_final_prompt():
    cleaned = last_session_row(row())
    assert [session["session_id"] for session in cleaned["sessions"]] == ["s2"]
    assert [event["event_id"] for event in cleaned["events"]] == ["e3"]
