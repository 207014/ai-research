from pathlib import Path

from brain3.checkpoint import archive_checkpoint


def test_archive_checkpoint_is_idempotent_and_preserves_content(tmp_path):
    source = tmp_path / "brain3.pt"
    source.write_bytes(b"stage-start-weights")
    first = archive_checkpoint(source, label="memory_start_0001792688")
    assert first is not None and first.exists()
    assert first.read_bytes() == b"stage-start-weights"
    source.write_bytes(b"overwritten-by-training")
    second = archive_checkpoint(source, label="memory_start_0001792688")
    assert second == first
    assert first.read_bytes() == b"stage-start-weights"


def test_archive_checkpoint_missing_source_is_not_an_error(tmp_path):
    assert archive_checkpoint(tmp_path / "absent.pt", label="x") is None
