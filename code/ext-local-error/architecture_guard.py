"""Source/design gate for the local-error neuron.

The old Brain3 language system is archived.  This guard binds only:
  - the active local-error neuron sources and tools
  - the single project table, README, and AGENTS contract
It never inspects a checkpoint, GPU state, or training admission.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "ARCHITECTURE_LOCK.json"
PROJECT_TABLE = ROOT / "docs" / "PROJECT_ROADMAP.md"
README = ROOT / "README.md"
AGENTS = ROOT / "AGENTS.md"
ARCHIVE = ROOT / "archive"


def sha(path: Path) -> str:
    """Hash text sources with LF normalization; keep byte identity otherwise."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def active_sources() -> dict[str, str]:
    files = sorted((ROOT / "brain3").rglob("*.py")) + sorted(
        (ROOT / "tools").rglob("*.py"))
    result: dict[str, str] = {}
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
        result[path.relative_to(ROOT).as_posix()] = sha(path)
    return result


def active_documents() -> dict[str, str]:
    result: dict[str, str] = {}
    for path in (PROJECT_TABLE, README, AGENTS):
        if not path.is_file():
            raise FileNotFoundError(path)
        text = path.read_text(encoding="utf-8")
        if len(text) < 100:
            raise RuntimeError(
                f"authoritative document is unexpectedly incomplete: {path}")
        result[path.relative_to(ROOT).as_posix()] = sha(path)
    return result


def snapshot() -> dict:
    return {
        "schema": "local-error-architecture-lock",
        "text_hash_contract": "sha256-lf-normalized",
        "scope": "sources_documents",
        "checkpoint_verified": False,
        "hardware_verified": False,
        "training_admitted": False,
        "sealed_at": datetime.datetime.now().astimezone().isoformat(),
        "sources": active_sources(),
        "documents": active_documents(),
    }


def load_lock() -> dict:
    if not LOCK.is_file():
        raise RuntimeError(
            "architecture lock is missing; seal after source/design review")
    data = json.loads(LOCK.read_text(encoding="utf-8"))
    if data.get("schema") != "local-error-architecture-lock":
        raise RuntimeError("architecture lock schema mismatch")
    return data



def _reject_archive_imports() -> None:
    """Archived code is history; it must never be imported by active sources."""
    pattern = re.compile(r"^\s*(from|import)\s+[^\n]*\barchive\b", re.M)
    for path in sorted((ROOT / "brain3").rglob("*.py")) + sorted(
            (ROOT / "tools").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        match = pattern.search(text)
        if match:
            raise RuntimeError(
                f"active source imports archived code: {path.relative_to(ROOT)}")


def _check_source_contract() -> None:
    lock = load_lock()
    if lock.get("text_hash_contract") != "sha256-lf-normalized":
        raise RuntimeError("architecture lock text hash contract mismatch")
    if lock.get("sources") != active_sources():
        raise RuntimeError("active source changed after architecture seal")
    if lock.get("documents") != active_documents():
        raise RuntimeError("design/project table changed after architecture seal")


def check_sources() -> dict:
    _check_source_contract()
    result = {
        "status": "ARCHITECTURE_SOURCES_SYNC_OK",
        "scope": "sources_documents",
        "checkpoint_verified": False,
        "hardware_verified": False,
        "training_admitted": False,
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return result


def check() -> dict:
    """Alias for the active source/design contract (no model checkpoint)."""
    return check_sources()


def _write_lock(data: dict) -> None:
    temp = LOCK.with_suffix(".json.tmp")
    if temp.exists():
        raise FileExistsError(temp)
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, LOCK)


def seal_sources() -> dict:
    _write_lock(snapshot())
    return check_sources()


def seal() -> dict:
    """Alias for source-only sealing; this project has no active model seal."""
    return seal_sources()


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--seal", action="store_true")
    group.add_argument("--check-sources", action="store_true")
    group.add_argument("--seal-sources", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.seal:
        seal()
    elif args.check_sources:
        check_sources()
    else:
        seal_sources()


if __name__ == "__main__":
    main()
