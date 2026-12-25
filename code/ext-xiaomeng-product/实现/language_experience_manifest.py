"""Strict manifest for explicitly selected local language experiences.

The manifest preserves dialogue turns and article boundaries. It does not scan
folders, retrieve knowledge, generate replies, or train a model.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence, Union

from text_sense import Boundary, TextDecodeError, read_document


class ExperienceManifestError(ValueError):
    """An explicitly selected corpus item violates the language contract."""


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _content_hash(kind: str, content: object) -> str:
    return hashlib.sha256(_canonical({"kind": kind, "content": content})).hexdigest()


def _validate_text(text: object, *, max_chars: int, field: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ExperienceManifestError(f"{field} must be non-empty text")
    if len(text) > max_chars:
        raise ExperienceManifestError(f"{field} exceeds max_chars")
    if "\ufffd" in text:
        raise ExperienceManifestError(f"{field} contains replacement characters")
    for char in text:
        category = unicodedata.category(char)
        if category in {"Cs", "Co"} or (category == "Cc" and char not in "\t\n\r"):
            raise ExperienceManifestError(f"{field} contains invalid control characters")
    return text


def _detokenize_lccc(turn: str) -> str:
    """Remove jieba boundary spaces while preserving ASCII word separation."""
    tokens = turn.split()
    if not tokens:
        return ""
    output = tokens[0]
    for token in tokens[1:]:
        previous = output[-1] if output else ""
        current = token[0] if token else ""
        keep_space = previous.isascii() and previous.isalnum() \
            and current.isascii() and current.isalnum()
        output += (" " if keep_space else "") + token
    return output


@dataclass(frozen=True, slots=True)
class DialogueExperience:
    source_id: str
    split: str
    dialog_id: str
    turns: tuple[str, ...]
    content_sha256: str

    @property
    def kind(self) -> str:
        return "dialogue"


@dataclass(frozen=True, slots=True)
class ArticleExperience:
    source_id: str
    split: str
    document_id: str
    path: str
    text: str
    encoding: str
    paragraph_boundaries: tuple[Boundary, ...]
    content_sha256: str

    @property
    def kind(self) -> str:
        return "article"


LanguageExperience = Union[DialogueExperience, ArticleExperience]


@dataclass(frozen=True, slots=True)
class RejectedExperience:
    source_id: str
    split: str
    item_id: str
    reason: str


class LanguageExperienceManifest:
    """A deterministic, split-safe manifest built from explicit local paths."""

    _SPLITS = frozenset({"train", "validation", "test"})

    @staticmethod
    def _sample_stride(value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("sample_stride must be a positive integer")
        return value

    def __init__(self) -> None:
        self._items = {split: [] for split in self._SPLITS}
        self._seen: dict[str, tuple[str, str]] = {}
        self._reserved_evaluation_hashes: set[str] = set()
        self._rejected: list[RejectedExperience] = []

    @property
    def rejected(self) -> tuple[RejectedExperience, ...]:
        return tuple(self._rejected)

    def items(self, split: str) -> tuple[LanguageExperience, ...]:
        self._validate_split(split)
        return tuple(self._items[split])

    def statistics(self) -> dict[str, object]:
        return {
            "counts": {split: len(self._items[split]) for split in sorted(self._SPLITS)},
            "rejected": len(self._rejected),
            "duplicates": sum(item.reason.startswith("duplicate") for item in self._rejected),
        }

    @classmethod
    def from_explicit_paths(
        cls,
        *,
        lccc_train: Optional[str | Path] = None,
        lccc_validation: Optional[str | Path] = None,
        lccc_test: Optional[str | Path] = None,
        naturalconv: Optional[str | Path] = None,
        articles: Sequence[str | Path] = (),
        max_dialogues_per_source: Optional[int] = None,
        max_turn_chars: int = 2100,
    ) -> "LanguageExperienceManifest":
        manifest = cls()
        # Reserve evaluation content before loading training sources, preventing
        # a duplicate train item from leaking into validation or test.
        if lccc_validation is not None:
            manifest.add_lccc(lccc_validation, "validation", max_dialogues_per_source,
                              max_turn_chars=max_turn_chars, reserve_evaluation=True)
        if lccc_test is not None:
            manifest.add_lccc(lccc_test, "test", max_dialogues_per_source,
                              max_turn_chars=max_turn_chars, reserve_evaluation=True)
        if lccc_train is not None:
            manifest.add_lccc(lccc_train, "train", max_dialogues_per_source,
                              max_turn_chars=max_turn_chars)
        if naturalconv is not None:
            manifest.add_naturalconv(naturalconv, "train", max_dialogues_per_source,
                                     max_turn_chars=max_turn_chars)
        for path in articles:
            manifest.add_article(path, "train")
        return manifest

    def add_lccc(self, path: str | Path, split: str,
                 limit: Optional[int] = None, *, max_turn_chars: int = 2100,
                 reserve_evaluation: bool = False,
                 sample_stride: int = 1) -> None:
        self._validate_split(split)
        sample_stride = self._sample_stride(sample_stride)
        selected = Path(path)
        if not selected.is_file():
            raise ExperienceManifestError("LCCC path must name a file")
        accepted = 0
        try:
            stream = gzip.open(selected, "rt", encoding="utf-8", errors="strict")
            with stream:
                for line_number, line in enumerate(stream, 1):
                    if limit is not None and accepted >= limit:
                        break
                    if (line_number - 1) % sample_stride != 0:
                        continue
                    try:
                        raw = json.loads(line)
                        if not isinstance(raw, list) or len(raw) < 2:
                            raise ExperienceManifestError("dialogue must contain at least two turns")
                        # LCCC stores tokenization spaces between Chinese words
                        # and often between individual characters. They are corpus
                        # annotations, not spoken/written dialogue boundaries.
                        turns = tuple(
                            _validate_text(_detokenize_lccc(turn), max_chars=max_turn_chars,
                                           field="turn")
                            for turn in raw
                        )
                        digest = _content_hash("dialogue", turns)
                        item = DialogueExperience(
                            source_id=str(selected.resolve()), split=split,
                            dialog_id=f"lccc:{line_number}", turns=turns,
                            content_sha256=digest,
                        )
                        if self._add(item, reserve_evaluation=reserve_evaluation):
                            accepted += 1
                    except (json.JSONDecodeError, ExperienceManifestError, TypeError) as exc:
                        self._reject(str(selected.resolve()), split, str(line_number), exc)
        except (OSError, UnicodeDecodeError) as exc:
            raise ExperienceManifestError("cannot strictly read LCCC file") from exc

    def add_naturalconv(self, path: str | Path, split: str = "train",
                        limit: Optional[int] = None, *, max_turn_chars: int = 2100,
                        sample_stride: int = 1) -> None:
        self._validate_split(split)
        sample_stride = self._sample_stride(sample_stride)
        selected = Path(path)
        if not selected.is_file():
            raise ExperienceManifestError("NaturalConv path must name a file")
        try:
            raw = json.loads(selected.read_text(encoding="utf-8", errors="strict"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExperienceManifestError("cannot strictly read NaturalConv file") from exc
        if not isinstance(raw, list):
            raise ExperienceManifestError("NaturalConv root must be a list")
        accepted = 0
        for index, entry in enumerate(raw):
            if limit is not None and accepted >= limit:
                break
            if index % sample_stride != 0:
                continue
            try:
                if not isinstance(entry, dict) or not isinstance(entry.get("content"), list):
                    raise ExperienceManifestError("NaturalConv item must contain content turns")
                turns = tuple(_validate_text(turn, max_chars=max_turn_chars, field="turn")
                              for turn in entry["content"])
                if len(turns) < 2:
                    raise ExperienceManifestError("dialogue must contain at least two turns")
                identity = str(entry.get("dialog_id", index))
                digest = _content_hash("dialogue", turns)
                item = DialogueExperience(
                    source_id=str(selected.resolve()), split=split,
                    dialog_id=f"naturalconv:{identity}", turns=turns,
                    content_sha256=digest,
                )
                if self._add(item):
                    accepted += 1
            except ExperienceManifestError as exc:
                self._reject(str(selected.resolve()), split, str(index), exc)

    def add_article(self, path: str | Path, split: str = "train") -> None:
        self._validate_split(split)
        try:
            document = read_document(path, source="book", role="input")
        except TextDecodeError as exc:
            raise ExperienceManifestError("cannot strictly read article") from exc
        item = ArticleExperience(
            source_id=document.path, split=split, document_id=document.document_id,
            path=document.path, text=document.text, encoding=document.encoding,
            paragraph_boundaries=document.paragraph_boundaries,
            content_sha256=document.content_sha256,
        )
        self._add(item, reserve_evaluation=split != "train")

    def iter_training_experiences(self, limit: Optional[int] = None) -> Iterator[LanguageExperience]:
        yield from self._iterate("train", limit)

    def iter_validation_experiences(self, limit: Optional[int] = None) -> Iterator[LanguageExperience]:
        yield from self._iterate("validation", limit)

    def iter_test_experiences(self, limit: Optional[int] = None) -> Iterator[LanguageExperience]:
        yield from self._iterate("test", limit)

    def _iterate(self, split: str, limit: Optional[int]) -> Iterator[LanguageExperience]:
        if limit is not None and (isinstance(limit, bool) or limit < 0):
            raise ValueError("limit must be a non-negative integer")
        items = self._items[split] if limit is None else self._items[split][:limit]
        yield from items

    def _add(self, item: LanguageExperience, *, reserve_evaluation: bool = False) -> bool:
        digest = item.content_sha256
        if item.split == "train" and digest in self._reserved_evaluation_hashes:
            self._rejected.append(RejectedExperience(
                item.source_id, item.split, self._item_id(item),
                "duplicate of reserved evaluation content",
            ))
            return False
        if digest in self._seen:
            previous_split, previous_id = self._seen[digest]
            self._rejected.append(RejectedExperience(
                item.source_id, item.split, self._item_id(item),
                f"duplicate of {previous_split}:{previous_id}",
            ))
            return False
        self._items[item.split].append(item)
        self._seen[digest] = (item.split, self._item_id(item))
        if reserve_evaluation:
            self._reserved_evaluation_hashes.add(digest)
        return True

    @staticmethod
    def _item_id(item: LanguageExperience) -> str:
        return item.dialog_id if isinstance(item, DialogueExperience) else item.document_id

    def _reject(self, source_id: str, split: str, item_id: str, exc: Exception) -> None:
        self._rejected.append(RejectedExperience(source_id, split, item_id,
                                                 f"{type(exc).__name__}: {exc}"))

    def _validate_split(self, split: str) -> None:
        if split not in self._SPLITS:
            raise ValueError("split must be train, validation, or test")


def render_for_language_cortex(experience: LanguageExperience) -> Union[str, tuple[str, ...]]:
    """Serialize structure without adding the outer BOS/EOS training envelope."""
    if isinstance(experience, DialogueExperience):
        return "<EOS>".join(experience.turns)
    if isinstance(experience, ArticleExperience):
        segments = tuple(
            experience.text[boundary.start:boundary.end]
            for boundary in experience.paragraph_boundaries
            if experience.text[boundary.start:boundary.end]
        )
        return segments
    raise TypeError("unsupported language experience")


__all__ = [
    "ArticleExperience", "DialogueExperience", "ExperienceManifestError",
    "LanguageExperience", "LanguageExperienceManifest", "RejectedExperience",
    "render_for_language_cortex",
]
