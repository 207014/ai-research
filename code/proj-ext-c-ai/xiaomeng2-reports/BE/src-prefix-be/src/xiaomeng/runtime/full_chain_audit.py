"""Disk-fact audit for the complete XiaoMeng production training chain.

The auditor reads the project's own durable output, never a fixture or a
function return value.  Two historical layouts must both be understood:

* the production layout writes one ledger namespace under
  ``<root>/ledger/<namespace>/`` and canonical events as
  ``<root>/events/event-*.json``;
* the live evidence layout writes an account under
  ``<root>/<environment>/<session>/evidence/`` whose canonical events are the
  append-only ``<root>/<environment>/<session>/evidence/events.jsonl``.

Namespace and event-layout resolution is explicit.  A caller may name the
namespace; without a name the auditor uses an unambiguous discovery.  When
more than one namespace is present and none was named, the audit fails closed
instead of guessing, because reconciling the wrong ledger would silently
credit one environment with another environment's facts.

The result separates two engineering facts that must not be conflated:

* ``structure_complete`` - required sources, ledger artifacts, event stream,
  frame artifacts and parseable episodes are all present;
* ``verified_transition_evidence_complete`` - at least one causally complete,
  independently VERIFIED transition exists whose content hash and referenced
  events check out.  This is *transition evidence*, not task learning: a
  screen pixel-change verification still carries no learning credit.

``task_learning_verified`` is always ``False`` here and is not settable by any
caller.  Task learning is an independent capability acceptance decision owned
by ``xiaomeng.learning.human_learning.HumanLearningEvaluator`` (behaviour
change, restart recovery, held-out novelty) and is deliberately neither
declared nor accepted by this engineering auditor.  A bare file count, and
even a structurally PASSED audit, never turns the task learning flag green.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from xiaomeng.events.models import ArtifactRef, CanonicalEvent

EVENT_JSONL = "events.jsonl"
LEDGER_FILES = ("checkpoint.json", "ledger.wal", "ledger.trust-anchor")
_VERIFICATION_STATUSES = frozenset({"VERIFIED", "FAILED", "INCONCLUSIVE"})
# Task learning is an independent capability acceptance decision.  This
# engineering audit neither measures it nor accepts a caller-supplied report.
TASK_LEARNING_NOTE = (
    "not assessed by this engineering audit; independent capability acceptance "
    "is owned by HumanLearningEvaluator and is not declared here")


@dataclass(frozen=True)
class LedgerAccount:
    """One resolvable durable ledger account and the layout that holds it."""

    namespace: str
    path: Path
    style: str  # "ledger_namespace" | "evidence"


@dataclass(frozen=True)
class _AccountDiscovery:
    accounts: tuple[LedgerAccount, ...]
    ambiguous: bool
    explicit_missing: tuple[str, ...]


@dataclass(frozen=True)
class AccountIdentity:
    """The identity one ledger account declares about **itself**.

    Read only from the account's own durable checkpoint ``config`` -- never
    inferred from the directory name -- so a relocated or substituted account
    (another environment's files placed under this namespace) is refused
    instead of silently adopted.  An unreadable/absent declaration returns the
    explicit reason, never a guess.
    """

    environment_id: str | None
    ledger_id: str | None
    error: str | None

    @property
    def declared(self) -> bool:
        return self.error is None and bool(self.environment_id)


def account_identity(account: LedgerAccount) -> AccountIdentity:
    """Read the environment/ledger identity the account's checkpoint declares."""
    checkpoint = account.path / "checkpoint.json"
    if not checkpoint.is_file():
        return AccountIdentity(None, None, "checkpoint.json is missing")
    try:
        payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - a damaged account is not an identity
        return AccountIdentity(
            None, None, f"checkpoint unreadable: {type(exc).__name__}: {exc}")
    if not isinstance(payload, Mapping):
        return AccountIdentity(None, None, "checkpoint is not an object")
    config = payload.get("config")
    if not isinstance(config, Mapping):
        return AccountIdentity(None, None, "checkpoint config is missing")
    environment_id = config.get("environment_id")
    ledger_id = config.get("ledger_id")
    if not isinstance(environment_id, str) or not environment_id.strip():
        return AccountIdentity(
            None, None, "checkpoint config declares no environment_id")
    return AccountIdentity(
        environment_id.strip(),
        ledger_id if isinstance(ledger_id, str) and ledger_id else None,
        None)



def has_ledger_files(path: Path) -> bool:
    return any((path / name).is_file() for name in LEDGER_FILES)


def discover_ledger_accounts(root: Path, namespace: str | None = None) -> _AccountDiscovery:
    """Resolve ledger accounts explicitly; never guess between several."""
    root = Path(root)
    if namespace is not None:
        name = str(namespace).strip()
        if not name:
            raise ValueError("ledger namespace cannot be empty")
        direct = root / "ledger" / name
        if has_ledger_files(direct):
            return _AccountDiscovery((LedgerAccount(name, direct, "ledger_namespace"),), False, ())
        nested = root / name
        if has_ledger_files(nested):
            return _AccountDiscovery((LedgerAccount(name, nested, "evidence"),), False, ())
        nested_evidence = root / name / "evidence"
        if has_ledger_files(nested_evidence):
            return _AccountDiscovery(
                (LedgerAccount(f"{name}/evidence", nested_evidence, "evidence"),), False, ())
        return _AccountDiscovery((), False, (name,))

    found: list[LedgerAccount] = []
    ledger_root = root / "ledger"
    if ledger_root.is_dir():
        if has_ledger_files(ledger_root):
            found.append(LedgerAccount("", ledger_root, "ledger_namespace"))
        for child in sorted(path for path in ledger_root.iterdir() if path.is_dir()):
            if has_ledger_files(child):
                found.append(LedgerAccount(child.name, child, "ledger_namespace"))
    # Live evidence layout: <root>/<environment>/<session>/evidence.
    for pattern in ("*/evidence", "*/*/evidence"):
        for child in sorted(root.glob(pattern)):
            if child.is_dir() and has_ledger_files(child):
                found.append(LedgerAccount(child.relative_to(root).as_posix(), child, "evidence"))

    deduped: dict[Path, LedgerAccount] = {}
    for account in found:
        deduped.setdefault(account.path.resolve(), account)
    accounts = tuple(sorted(deduped.values(), key=lambda item: item.namespace))
    return _AccountDiscovery(accounts, len(accounts) > 1, ())


def discover_event_locations(root: Path, accounts: tuple[LedgerAccount, ...]) -> tuple[tuple[str, Path], ...]:
    """Return every existing event location for the resolved accounts."""
    root = Path(root)
    locations: list[tuple[str, Path]] = []
    events_dir = root / "events"
    if events_dir.is_dir() and any(events_dir.glob("*.json")):
        locations.append(("event_files", events_dir))
    jsonl = root / EVENT_JSONL
    if jsonl.is_file():
        locations.append(("events_jsonl", jsonl))
    for account in accounts:
        account_events = account.path / "events"
        if account_events.is_dir() and any(account_events.glob("*.json")):
            locations.append(("event_files", account_events))
        account_jsonl = account.path / EVENT_JSONL
        if account_jsonl.is_file():
            locations.append(("events_jsonl", account_jsonl))
    deduped: dict[Path, tuple[str, Path]] = {}
    for style, path in locations:
        deduped.setdefault(path.resolve(), (style, path))
    return tuple(sorted(deduped.values(), key=lambda item: str(item[1])))


def _canonical_event_from_mapping(data: dict[str, Any]) -> CanonicalEvent:
    """Rebuild one canonical event from either on-disk representation."""
    artifact_data = data.get("artifact")
    artifact = ArtifactRef.from_dict(artifact_data) if artifact_data else None
    return CanonicalEvent(
        event_id=data["event_id"], session_id=data["session_id"],
        environment_id=data["environment_id"], modality=data["modality"],
        source=data["source"], monotonic_ns=data["monotonic_ns"],
        wall_time_ns=data["wall_time_ns"], health=data["health"],
        artifact=artifact, payload=data.get("payload", {}),
        generation=data.get("generation", "bootstrap"),
        permission_scope=data.get("permission_scope", "local"),
    )


@dataclass
class EventScan:
    event_ids: set[str] = field(default_factory=set)
    environment_ids: set[str] = field(default_factory=set)
    sources: set[str] = field(default_factory=set)
    valid: int = 0
    corrupt: int = 0
    layouts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _scan_event_file(path: Path, scan: EventScan) -> None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        event = _canonical_event_from_mapping(data)
        stored = data.get("content_hash")
        if stored is not None and stored != event.content_hash:
            raise ValueError("event content hash mismatch")
    except Exception as exc:
        scan.corrupt += 1
        scan.errors.append(f"event {path.name}: {type(exc).__name__}: {exc}")
        return
    scan.valid += 1
    scan.event_ids.add(event.event_id)
    scan.environment_ids.add(str(event.environment_id))
    scan.sources.add(str(event.source))


def _scan_events_jsonl(path: Path, scan: EventScan) -> None:
    previous = "GENESIS"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception as exc:
        scan.corrupt += 1
        scan.errors.append(f"events.jsonl {path}: {type(exc).__name__}: {exc}")
        return
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            payload = record.get("event", record)
            event = _canonical_event_from_mapping(payload)
            stored = record.get("content_hash")
            if stored is not None and stored != event.content_hash:
                raise ValueError("event content hash mismatch")
            if "prev_hash" in record:
                if record["prev_hash"] != previous:
                    raise ValueError("event hash chain mismatch")
                previous = stored if stored is not None else event.content_hash
        except Exception as exc:
            scan.corrupt += 1
            scan.errors.append(f"events.jsonl {path.name}:{line_no}: {type(exc).__name__}: {exc}")
            continue
        scan.valid += 1
        scan.event_ids.add(event.event_id)
        scan.environment_ids.add(str(event.environment_id))
        scan.sources.add(str(event.source))


def scan_events(locations: tuple[tuple[str, Path], ...]) -> EventScan:
    scan = EventScan()
    for style, path in locations:
        before = scan.corrupt
        if style == "events_jsonl":
            _scan_events_jsonl(path, scan)
        else:
            for event_path in sorted(path.glob("*.json")):
                _scan_event_file(event_path, scan)
        scan.layouts[str(path)] = scan.corrupt - before
    return scan


def _episode_content_hash(payload: dict[str, Any]) -> str | None:
    try:
        identity = {
            "events": list(payload["source_event_ids"]),
            "prediction_id": payload.get("prediction_id"),
            "authorization_ref": payload.get("authorization_ref"),
            "execution_ref": payload.get("execution_ref"),
            "verification_status": payload.get("verification_status"),
            "generation": payload.get("generation"),
            "action_key": payload.get("action_key"),
        }
    except KeyError:
        return None
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass
class EpisodeScan:
    total: int = 0
    verified: int = 0
    verified_complete: int = 0
    corrupt: int = 0
    errors: list[str] = field(default_factory=list)


def scan_episodes(
    episodes_dir: Path,
    event_ids: set[str],
    environment_ids: set[str] | None = None,
) -> EpisodeScan:
    scan = EpisodeScan()
    if not episodes_dir.is_dir():
        return scan
    environments = environment_ids or set()
    for path in sorted(episodes_dir.glob("episode-*.json")):
        scan.total += 1
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("episode manifest is not an object")
            status = payload.get("verification_status")
            if status not in _VERIFICATION_STATUSES:
                raise ValueError(f"invalid verification_status: {status!r}")
            digest = _episode_content_hash(payload)
            if digest is None or digest != payload.get("content_hash"):
                raise ValueError("episode content hash mismatch")
            if payload.get("episode_id") != f"episode-{digest[:24]}":
                raise ValueError("episode id does not match its content hash")
        except Exception as exc:
            scan.corrupt += 1
            scan.errors.append(f"episode {path.name}: {type(exc).__name__}: {exc}")
            continue
        if status == "VERIFIED":
            scan.verified += 1
            refs = tuple(str(ref) for ref in payload.get("source_event_ids", ()) if str(ref))
            if (payload.get("prediction_id")
                    and refs and event_ids
                    and all(ref in event_ids for ref in refs)
                    and (not environments
                         or str(payload.get("environment_id")) in environments)):
                scan.verified_complete += 1
    return scan


def _count_glob(directory: Path, pattern: str) -> int:
    return len(tuple(directory.glob(pattern))) if directory.is_dir() else 0


@dataclass(frozen=True)
class FullChainAudit:
    root: Path
    status: str
    required_sources: tuple[str, ...]
    present_sources: tuple[str, ...]
    event_count: int
    frame_artifact_count: int
    episode_count: int
    manual_episode_count: int
    candidate_count: int
    pending_predictions: int
    missing_requirements: tuple[str, ...]
    # Layout resolution and honest classification (additive; existing keys are
    # kept so persisted ``full-chain-audit.json`` consumers stay compatible).
    ledger_namespace: str | None = None
    namespace_resolution: str = "none"
    event_layouts: tuple[str, ...] = ()
    corrupt_event_count: int = 0
    verified_episode_count: int = 0
    verified_transition_complete_count: int = 0
    corrupt_episode_count: int = 0
    structure_complete: bool = False
    verified_transition_evidence_complete: bool = False
    task_learning_verified: bool = False
    task_learning_note: str = ""
    errors: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return self.status == "PASSED"

    def summary(self) -> str:
        return (
            f"{self.status}: namespace={self.ledger_namespace!r} "
            f"({self.namespace_resolution}), events={self.event_count} "
            f"(corrupt={self.corrupt_event_count}), frames={self.frame_artifact_count}, "
            f"episodes={self.episode_count} (verified={self.verified_episode_count}, "
            f"transition_complete={self.verified_transition_complete_count}, "
            f"corrupt={self.corrupt_episode_count}), pending={self.pending_predictions}, "
            f"structure_complete={self.structure_complete}, "
            f"verified_transition_evidence_complete={self.verified_transition_evidence_complete}, "
            f"task_learning_verified={self.task_learning_verified} "
            f"({self.task_learning_note})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root), "status": self.status,
            "required_sources": list(self.required_sources),
            "present_sources": list(self.present_sources),
            "event_count": self.event_count,
            "frame_artifact_count": self.frame_artifact_count,
            "episode_count": self.episode_count,
            "manual_episode_count": self.manual_episode_count,
            "candidate_count": self.candidate_count,
            "pending_predictions": self.pending_predictions,
            "missing_requirements": list(self.missing_requirements),
            "ledger_namespace": self.ledger_namespace,
            "namespace_resolution": self.namespace_resolution,
            "event_layouts": list(self.event_layouts),
            "corrupt_event_count": self.corrupt_event_count,
            "verified_episode_count": self.verified_episode_count,
            "verified_transition_complete_count": self.verified_transition_complete_count,
            "corrupt_episode_count": self.corrupt_episode_count,
            "structure_complete": self.structure_complete,
            "verified_transition_evidence_complete": self.verified_transition_evidence_complete,
            "task_learning_verified": self.task_learning_verified,
            "task_learning_note": self.task_learning_note,
            "errors": list(self.errors),
        }


class FullChainAuditor:
    """Checks the project output itself, not a synthetic fixture or return value."""

    REQUIRED_SOURCES = (
        "production_boot", "production_continuous_observer", "production_policy",
        "production_p1_prediction", "production_action",
        "production_independent_verifier", "production_p1_settlement",
    )

    def audit(
        self,
        root: Path,
        *,
        require_training_episode: bool = True,
        namespace: str | None = None,
    ) -> FullChainAudit:
        """Audit the durable output.

        ``require_training_episode`` gates the verified-transition-evidence
        check (kept for callers that audit an observation-only session).

        ``task_learning_verified`` is always ``False``: this auditor performs
        no capability acceptance and takes no caller-supplied learning report.
        Independent capability acceptance belongs to
        ``HumanLearningEvaluator``, not to this engineering audit.
        """
        root = Path(root)
        missing: list[str] = []
        errors: list[str] = []

        discovery = discover_ledger_accounts(root, namespace)
        if namespace is not None:
            namespace_resolution = "explicit"
        elif discovery.ambiguous:
            namespace_resolution = "ambiguous"
        elif discovery.accounts:
            namespace_resolution = "discovered"
        else:
            namespace_resolution = "none"

        accounts = discovery.accounts
        if discovery.ambiguous:
            names = ",".join(account.namespace for account in accounts)
            missing.append(f"ledger_namespace:ambiguous:{names}")
        if discovery.explicit_missing:
            missing.append(f"ledger_namespace:{discovery.explicit_missing[0]}:missing")
        if not accounts and namespace is None:
            missing.append("ledger")

        resolved_namespace = accounts[0].namespace if len(accounts) == 1 else namespace
        if namespace is not None and discovery.accounts:
            resolved_namespace = discovery.accounts[0].namespace
        selected = accounts if len(accounts) == 1 else ()
        event_locations = discover_event_locations(root, selected)
        scan = scan_events(event_locations)
        if scan.corrupt:
            missing.append(f"events:corrupt:{scan.corrupt}")
        if scan.valid == 0:
            missing.append("events")

        present_sources = tuple(sorted(scan.sources))
        for required in self.REQUIRED_SOURCES:
            if required not in scan.sources:
                missing.append(f"event_source:{required}")

        pending = 0
        if selected:
            account = selected[0]
            checkpoint = account.path / "checkpoint.json"
            for name in LEDGER_FILES:
                if not (account.path / name).is_file():
                    missing.append(f"artifact:ledger/{account.namespace}/{name}")
            if checkpoint.is_file():
                try:
                    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
                    pending = sum(
                        1 for entry in payload.get("entries", ())
                        if entry.get("lifecycle_state") == "PENDING")
                except Exception as exc:
                    pending = -1
                    errors.append(f"checkpoint: {type(exc).__name__}: {exc}")
                    missing.append("ledger_checkpoint:corrupt")
            if pending != 0:
                missing.append("pending_predictions==0")
        elif namespace is not None:
            missing.append("ledger_checkpoint:unavailable")

        memory_journal = self._resolve_memory_journal(root, resolved_namespace)
        if memory_journal is None:
            missing.append("artifact:memory/governance.journal")

        frames = root / "artifacts" / "frames"
        frame_count = _count_glob(frames, "*.npy")
        if frame_count == 0:
            missing.append("frame_artifacts")

        episode_scan = scan_episodes(
            root / "episodes", scan.event_ids, scan.environment_ids)
        errors.extend(episode_scan.errors)
        if episode_scan.corrupt:
            missing.append(f"episodes:corrupt:{episode_scan.corrupt}")
        if require_training_episode:
            if episode_scan.total == 0:
                missing.append("verified_transition_evidence")
            elif episode_scan.verified_complete == 0:
                missing.append("verified_transition_evidence:incomplete")

        manual_count = _count_glob(root / "manual-episodes", "*.json")
        candidate_count = self._count_candidates(root)

        structure_missing = [
            item for item in missing
            if not item.startswith("verified_transition_evidence")
        ]
        verified_transition_evidence_complete = (
            namespace_resolution in {"explicit", "discovered"}
            and episode_scan.verified_complete > 0
            and pending == 0
            and scan.corrupt == 0)
        structure_complete = not structure_missing and namespace_resolution in {"explicit", "discovered"}
        # Engineering audit only: never declare task learning from evidence
        # completeness, and never accept a caller-constructed report.
        task_learning_verified = False
        task_learning_note = TASK_LEARNING_NOTE

        missing = list(dict.fromkeys(missing))
        return FullChainAudit(
            root=root,
            status="PASSED" if not missing else "BLOCKED",
            required_sources=self.REQUIRED_SOURCES,
            present_sources=present_sources,
            event_count=scan.valid,
            frame_artifact_count=frame_count,
            episode_count=episode_scan.total,
            manual_episode_count=manual_count,
            candidate_count=candidate_count,
            pending_predictions=pending,
            missing_requirements=tuple(sorted(missing)),
            ledger_namespace=resolved_namespace,
            namespace_resolution=namespace_resolution,
            event_layouts=tuple(sorted(scan.layouts)),
            corrupt_event_count=scan.corrupt,
            verified_episode_count=episode_scan.verified,
            verified_transition_complete_count=episode_scan.verified_complete,
            corrupt_episode_count=episode_scan.corrupt,
            structure_complete=structure_complete,
            verified_transition_evidence_complete=verified_transition_evidence_complete,
            task_learning_verified=task_learning_verified,
            task_learning_note=task_learning_note,
            errors=tuple(errors),
        )

    @staticmethod
    def _resolve_memory_journal(root: Path, namespace: str | None) -> Path | None:
        candidates: list[Path] = [root / "memory" / "governance.journal"]
        if namespace:
            candidates.append(root / "memory" / namespace / "governance.journal")
        memory_root = root / "memory"
        if memory_root.is_dir():
            candidates.extend(sorted(memory_root.glob("*/governance.journal")))
        for path in candidates:
            if path.is_file():
                return path
        return None

    @staticmethod
    def _count_candidates(root: Path) -> int:
        names: set[str] = set()
        for directory in (root / "candidates", root / "candidate-registry"):
            if directory.is_dir():
                names.update(path.name for path in directory.glob("*.json"))
        return len(names)
