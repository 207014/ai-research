"""把对话里用户说过的事实写入持久记忆库，并支持"回复前召回"。

这是"无限记忆/无限上下文"的写入侧与召回侧（不碰权重）：
- 事实抽取：保守的规则抽取（数字+单位、日期、星期+时间、金额），宁缺毋滥；
- 写入：`batch` 只控制 staging 分块；一次调用只发布一个事务/一个可见版本。
  分块是为了避免 `stage_observed` 的单条 SQL 变量上限（一次写 >1 万条会
  "too many SQL variables"；E1 实测见 research/memory_scale），不是多次提交；
- 召回：`scaled_view` 按库规模自动放大检索预算（E1：100 万条 recall@64=100%、316ms）。

设计约束：不引入第二模型；事实以 token 身份存储；写入/召回都受 learning_stage
门禁（Foundation 不可读持久记忆）。
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from .learning_stages import LearningStage, require
from .persistent_memory import (
    EvidenceRecord, MemoryCandidate, ObservedEvidence, PersistentMemoryStore,
    scaled_view,
)

DEFAULT_BATCH = 200

FACT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("date", re.compile(r"(?P<value>\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*[日号])")),
    ("weekday_time", re.compile(
        r"(?P<value>(?:周|星期)[一二三四五六日天](?:上午|下午|晚上|早上)?"
        r"(?:\d{1,2}\s*[点:：]\s*\d{0,2}\s*分?)?)")),
    ("money", re.compile(r"(?P<value>\d+(?:\.\d+)?\s*(?:万|千)?\s*元(?:钱)?)")),
    ("number_unit", re.compile(
        r"(?P<value>\d[\d,.]*(?:\s*(?:到|至|~|-|—)\s*\d[\d,.]*)?\s*"
        r"(?:字|元|块|毛|万|千|平方米|平米|公里|千米|米|厘米|毫米|"
        r"公斤|千克|斤|克|毫升|升|天|周|个月|月|年|岁|人|点|分|分钟|"
        r"小时|秒|号|楼|单元|室|折|%|GB|G|MB|瓶|罐|袋|盒|包|箱|桶|"
        r"张|个|盏|支|件|台|辆|本|只|次|遍|层|把|副|双|套))")),
)


def _clause_span(text: str, start: int) -> tuple[int, int]:
    """The clause containing a fact, trimmed to something a model can read."""
    separators = "。！？!?；;\n"
    left = max(text.rfind(separator, 0, start) for separator in separators) + 1
    right_candidates = [text.find(separator, start) for separator in separators]
    right_candidates = [position for position in right_candidates if position != -1]
    right = min(right_candidates) if right_candidates else len(text)
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1].isspace():
        right -= 1
    return left, right


def extract_facts(text: str) -> list[dict[str, Any]]:
    """Conservative rule-based fact extraction; never invents facts."""
    if not text:
        return []
    found: list[dict[str, Any]] = []
    accepted: list[tuple[int, int]] = []
    for kind, pattern in FACT_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            # 日期优先：它的子串（如"2027年""3月"）不再被 number_unit 重复抽取
            if any(start < other_end and end > other_start
                   for other_start, other_end in accepted):
                continue
            value = match.group("value").strip()
            if not value:
                continue
            accepted.append((start, end))
            left, right = _clause_span(text, start)
            found.append({"kind": kind, "value": value,
                          "sentence": text[left:right],
                          "source_start": left, "source_end": right,
                          "focus_start": start - left, "focus_end": end - left})
    return sorted(found, key=lambda fact: fact["source_start"] + fact["focus_start"])


def _evidence_id(partition: str, sample_id: str, event_id: str,
                 tokenizer_sha256: str, source_hash: str,
                 start: int, end: int, focus_start: int | None,
                 focus_end: int | None) -> str:
    identity = [partition, sample_id, event_id, tokenizer_sha256, source_hash,
                start, end, focus_start, focus_end]
    digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()
    return f"dlg_{digest}"


def _declared_facts(content: str, annotations: object) -> list[dict[str, Any]]:
    """Validate upstream source annotations without inventing semantic labels.

    source_start/end locate the exact literal value in the original user event.
    supersedes contains earlier evidence identities, not values or answer text.
    These are observations available before answering, never target-derived
    copy labels. Unannotated text keeps its original lexical representation.
    """
    if annotations is None:
        return []
    if not isinstance(annotations, (list, tuple)):
        raise ValueError("fact_annotations must be a sequence")
    result: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    allowed = {"entity", "attribute", "value", "source_start", "source_end",
               "supersedes", "annotation_source"}
    for annotation in annotations:
        if not isinstance(annotation, dict) or set(annotation) - allowed:
            raise ValueError("fact annotation has unknown fields")
        for name in ("entity", "attribute", "value", "annotation_source"):
            if not isinstance(annotation.get(name), str) or not annotation[name].strip():
                raise ValueError(f"fact annotation requires {name}")
        start, end = annotation.get("source_start"), annotation.get("source_end")
        if (type(start) is not int or type(end) is not int
                or not 0 <= start < end <= len(content)
                or content[start:end] != annotation["value"]):
            raise ValueError("fact annotation value must match its original source span")
        if (start, end) in seen:
            raise ValueError("one source span cannot have competing fact annotations")
        seen.add((start, end))
        supersedes = annotation.get("supersedes", ())
        if (not isinstance(supersedes, (list, tuple))
                or any(not isinstance(item, str) or not item for item in supersedes)
                or len(set(supersedes)) != len(supersedes)):
            raise ValueError("supersedes must be unique explicit evidence identities")
        left, right = _clause_span(content, start)
        if end > right:
            # A declared literal may cross a sentence boundary. Preserve the
            # complete event rather than silently truncating the declaration.
            left, right = 0, len(content)
        result.append({
            "kind": "declared", "value": annotation["value"],
            "sentence": content[left:right], "source_start": left, "source_end": right,
            "focus_start": start - left, "focus_end": end - left,
            "entity": annotation["entity"], "attribute": annotation["attribute"],
            "supersedes": tuple(supersedes), "annotation_source": annotation["annotation_source"],
        })
    return result




def _event_time_int(observed_time: object) -> int | None:
    """Epoch seconds only for real supplied time; unknown time stays unknown.

    Older event courses also contain non-ISO placeholders. Both absent and
    unparseable source times remain None; observed_at independently carries
    ingest order, and must never masquerade as a 1970 validity timestamp.
    """
    if type(observed_time) is int:
        return observed_time if observed_time >= 0 else None
    text = str(observed_time or "").strip()
    if text:
        try:
            parsed = datetime.fromisoformat(text)
            # ISO timestamps without an offset are interpreted as UTC by the
            # project contract. ``datetime.timestamp()`` otherwise uses the
            # host's local timezone, so the same event would sort differently
            # after restore on another machine.
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            timestamp = int(parsed.timestamp())
            return timestamp if timestamp >= 0 else None
        except (ValueError, OverflowError, OSError):
            pass
    return None

def write_dialogue_facts(
    store: PersistentMemoryStore,
    dialogues: Iterable[dict[str, Any]],
    tokenizer: Any,
    *,
    tokenizer_sha256: str,
    partition: str = "dialogue",
    observed_start: int = 1_000,
    stage: LearningStage | str = LearningStage.MEMORY_PRETRAINING,
    batch: int = DEFAULT_BATCH,
    source_type: str | None = None,
) -> dict[str, Any]:
    """Write facts from user turns; returns counts and the evidence ids."""
    require(stage, "offline_evidence_ingest")
    if len(tokenizer_sha256) != 64:
        raise ValueError("tokenizer_sha256 must be a full SHA-256")
    if type(batch) is not int or batch <= 0:
        raise ValueError("batch must be a positive integer")

    records: list[EvidenceRecord] = []
    evidence_ids: list[str] = []
    next_observed = int(observed_start)
    for dialogue in dialogues:
        sample_id = str(dialogue.get("sample_id") or dialogue.get("user_id") or "dialogue")
        for event in dialogue.get("events") or []:
            if str(event.get("role")) != "user":
                continue
            content = str(event.get("content") or "")
            event_id = str(event.get("event_id") or "")
            if not event_id:
                raise ValueError("dialogue evidence requires a stable event_id")
            source_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            facts = extract_facts(content)
            declared = _declared_facts(content, event.get("fact_annotations"))
            for annotation in declared:
                start = annotation["source_start"] + annotation["focus_start"]
                end = annotation["source_start"] + annotation["focus_end"]
                facts = [fact for fact in facts if not (
                    fact["source_start"] + fact["focus_start"] < end and
                    fact["source_start"] + fact["focus_end"] > start)]
            facts.extend(declared)
            # Literal numeric indexing must not discard a different clause
            # containing a name, instruction or other nonnumeric observation.
            covered = {(fact["source_start"], fact["source_end"]) for fact in facts}
            for match in re.finditer(r"[^。！？!?；;\n]+", content):
                left, right = _clause_span(content, match.start())
                if left < right and (left, right) not in covered:
                    facts.append({"kind": "clause", "sentence": content[left:right],
                                  "source_start": left, "source_end": right,
                                  "focus_start": None, "focus_end": None})
            facts.sort(key=lambda fact: (
                fact["source_start"], fact["focus_start"] if fact["focus_start"] is not None else -1))
            for fact in facts:
                evidence_id = _evidence_id(
                    partition, sample_id, event_id, tokenizer_sha256, source_hash,
                    fact["source_start"], fact["source_end"],
                    fact["focus_start"], fact["focus_end"])
                # 证据文本保留"包含该事实的原始分句"：只存"键=值"时，
                # 问题里的词（字数/要求/时间…）在倒排索引里根本不存在，
                # 召回会全部落空（2026-10-23 预检实测：自然提问 candidates=0）。
                # 句子里同时带着值本身（复制通道仍能逐字抄）和问题的线索词。
                text = fact["sentence"]
                ids = list(tokenizer.encode(text).ids)
                if len(ids) < 2:
                    continue
                annotation_tokens: tuple[int, ...] = ()
                if fact["kind"] == "declared":
                    annotation_text = json.dumps({
                        "evidence_id": evidence_id,
                        "entity": fact["entity"], "attribute": fact["attribute"],
                        "value": fact["value"], "supersedes": fact["supersedes"],
                        "annotation_source": fact["annotation_source"],
                    }, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    annotation_tokens = tuple(tokenizer.encode(annotation_text + "\n").ids)
                records.append(EvidenceRecord(
                    evidence_id=evidence_id,
                    source_type=source_type or ("dialogue_clause" if fact["kind"] == "clause" else "dialogue_fact"),
                    text=text, token_ids=tuple(ids), partition=partition,
                    tokenizer_sha256=tokenizer_sha256,
                    source_event_time=_event_time_int(event.get("observed_time")),
                    valid_at=_event_time_int(event.get("valid_at")),
                    source_ref=f"{sample_id}:{event_id}",
                    source_event_id=event_id, source_text_sha256=source_hash,
                    source_start=fact["source_start"], source_end=fact["source_end"],
                    focus_start=fact["focus_start"], focus_end=fact["focus_end"],
                    entity=fact.get("entity"), attribute=fact.get("attribute"),
                    value=fact["value"] if fact["kind"] == "declared" else None,
                    supersedes=fact.get("supersedes", ()),
                    annotation_source=fact.get("annotation_source"),
                    annotation_token_ids=annotation_tokens))
                evidence_ids.append(evidence_id)

    # Raw evidence is immutable and not readable until its observation commits.
    # A call publishes one version even when ingestion/staging uses many chunks;
    # otherwise a late chunk failure exposes half of one source event.
    for start in range(0, len(records), int(batch)):
        chunk = records[start:start + int(batch)]
        store.ingest_evidence(chunk, stage=stage)
    transactions = 0
    if records:
        transaction = store.begin_transaction(stage=stage)
        try:
            require(stage, "teacher_forced_memory_commit")
            for start in range(0, len(records), int(batch)):
                chunk = records[start:start + int(batch)]
                store.stage_observed(
                    transaction,
                    [ObservedEvidence(evidence_id=record.evidence_id,
                                      observed_at=next_observed + start + offset)
                     for offset, record in enumerate(chunk)],
                    stage=stage, teacher_forced=True)
            store.commit_transaction(transaction)
        except Exception:
            store.abort_transaction(transaction)
            raise
        transactions = 1
    return {"facts": len(records), "transactions": transactions,
            "evidence_ids": evidence_ids, "latest_version": store.latest_version}


def recall_for_text(
    store: PersistentMemoryStore,
    tokenizer: Any,
    text: str,
    *,
    partitions: Sequence[str] = ("dialogue",),
    observed_through: int = 10 ** 9,
    stage: LearningStage | str = LearningStage.MEMORY_PRETRAINING,
) -> tuple[MemoryCandidate, ...]:
    """Recall evidence for the text about to be answered/corrected."""
    require(stage, "persistent_memory_read")
    view = scaled_view(store, partitions=partitions,
                       observed_through=int(observed_through))
    query_ids = list(tokenizer.encode(text).ids)
    if not query_ids:
        return ()
    return store.candidates(view, query_ids, stage=stage)
