import json

import pytest

from text_sense import CursorError, TextDecodeError, deserialize_cursor, read_document


def write_bytes(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_utf8_bom_and_stable_ids(tmp_path):
    path = write_bytes(tmp_path, "bom.txt", b"\xef\xbb\xbfA\xe4\xb8\xad.\nB")
    first = read_document(path, source="book", stream_id="shared")
    second = read_document(path, source="book", stream_id="shared")
    assert first.encoding == "utf-8-sig"
    assert first.text == "A中.\nB"
    assert first.document_id == second.document_id
    assert first.content_sha256 == second.content_sha256


def test_gb18030_and_unified_self_expression_contract(tmp_path):
    path = write_bytes(tmp_path, "book.txt", "你好，世界。".encode("gb18030"))
    document = read_document(path, source="self_expression", stream_id="loop-1")
    assert document.encoding == "gb18030"
    assert document.role == "self_expression"
    events = list(document.iter_events())
    assert "".join(event.character for event in events) == document.text
    assert all(event.stream_id == "loop-1" for event in events)


def test_order_boundaries_and_one_character_events(tmp_path):
    path = write_bytes(tmp_path, "text.txt", "第一句。第二句！\n第三句?".encode())
    document = read_document(path, source="user")
    events = list(document.iter_events())
    assert [e.sequence for e in events] == list(range(len(document.text)))
    assert [(e.char_start, e.char_end) for e in events] == [(i, i + 1) for i in range(len(events))]
    assert all(e.document_boundary == document.document_boundary for e in events)
    assert events[0].paragraph_boundary == events[7].paragraph_boundary
    assert events[0].sentence_boundary.end == 4
    assert events[4].sentence_boundary.end == 8
    assert json.loads(json.dumps(events[0].to_dict(), ensure_ascii=False))["event_type"] == "character"


def test_ordered_chunks_and_exact_breakpoint_recovery(tmp_path):
    document = read_document(write_bytes(tmp_path, "text.txt", b"abcdef"), source="external")
    chunks = list(document.iter_events(chunk_size=2))
    assert [event.character for chunk in chunks for event in chunk] == list("abcdef")
    cursor = document.cursor_after(list(document.iter_events())[2])
    serialized = cursor.to_json()
    assert [e.character for e in document.iter_events(deserialize_cursor(serialized))] == list("def")
    assert [e.character for e in document.iter_events(serialized)] == list("def")


def test_duplicate_and_invalid_cursors_fail_closed(tmp_path):
    document = read_document(write_bytes(tmp_path, "text.txt", b"abc"), source="user")
    cursor = document.cursor_at(1)
    assert [e.character for e in document.iter_events(cursor)] == [e.character for e in document.iter_events(cursor)]
    bad_hash = dict(cursor.to_dict(), content_sha256="0" * 64)
    with pytest.raises(CursorError):
        list(document.iter_events(bad_hash))
    with pytest.raises(CursorError):
        list(document.iter_events(dict(cursor.to_dict(), next_char_start=2)))
    with pytest.raises(CursorError):
        deserialize_cursor(json.dumps(dict(cursor.to_dict(), next_sequence=-1)))


@pytest.mark.parametrize("data", [b"", b"\xff", b"abc\x00def", "cafÃ©".encode("utf-8"), "锟斤拷".encode("utf-8")])
def test_empty_undecodable_corrupt_and_control_text_rejected(tmp_path, data):
    with pytest.raises(TextDecodeError):
        read_document(write_bytes(tmp_path, "bad.txt", data))
