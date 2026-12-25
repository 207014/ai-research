"""Fail-closed recovery orchestration for the complete production runtime.

Recovery runs before a new session is allowed.  It reconciles the durable
layers it can actually verify and refuses to guess which ledger account a data
root means:

* a named namespace is used as given;
* an unambiguous discovery is used without a name;
* several namespaces with no name is an error, not a coin flip.

One subject, several environments: a run may **declare** the account its own
environment uses (``namespace`` + ``declared_environment_id``) and create it
for the first time on a root that already carries other environments' accounts
(``allow_uncreated_account``).  Even then only that account's own facts are
reconciled -- another environment's account is reported, never borrowed,
merged, or credited here -- and an account that declares a different
environment than the run is refused with the names in the reason.

Both the production ``events/event-*.json`` layout and the live
``events.jsonl`` layout are read.  Episodes are credited only when their
verification status and content hash verify; a corrupt or unverified episode
never counts as recovered learning evidence.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from xiaomeng.runtime.full_chain_audit import (
    account_identity,
    discover_event_locations,
    discover_ledger_accounts,
    scan_episodes,
    scan_events,
)


@dataclass(frozen=True)
class RecoveryReport:
    status: str
    recovered_prediction_ids: tuple[str, ...]
    verified_event_count: int
    verified_episode_count: int
    errors: tuple[str, ...]
    # Additive layout/classification fields; existing consumers keep working.
    ledger_namespace: str | None = None
    namespace_resolution: str = "none"
    corrupt_event_count: int = 0
    corrupt_episode_count: int = 0
    event_layouts: tuple[str, ...] = ()
    # Additive account-attribution fields (multi-environment subject roots).
    # ``available_accounts`` names every account present on this root so a
    # refusal can say what it saw; ``account_*`` describe the one account this
    # reconciliation selected (the run's own declared account).
    available_accounts: tuple[str, ...] = ()
    account_present: bool = False
    account_environment_id: str | None = None
    account_ledger_id: str | None = None

    @property
    def ready(self) -> bool:
        return self.status == "READY"


def _account_leftovers(root: Path, namespace: str) -> tuple[str, ...]:
    """Paths that claim this namespace but carry no usable ledger account.

    A namespace directory that exists and is non-empty yet holds none of the
    ledger files is a partial/foreign layout, never a fresh account: it must
    fail closed instead of being silently (re)created.
    """
    leftovers: list[str] = []
    for path in (root / "ledger" / namespace, root / namespace,
                 root / namespace / "evidence"):
        try:
            if path.is_dir() and any(path.iterdir()):
                leftovers.append(path.relative_to(root).as_posix())
        except OSError as exc:
            leftovers.append(f"{path.relative_to(root).as_posix()} (unreadable: {exc})")
    return tuple(leftovers)


class RecoveryCoordinator:
    """Reconciles persisted runtime layers before allowing a new run."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def inspect(
        self,
        *,
        namespace: str | None = None,
        declared_environment_id: str | None = None,
        allow_uncreated_account: bool = False,
    ) -> RecoveryReport:
        """Reconcile the durable layers this root holds.

        ``namespace`` names the account to reconcile (the run's own
        descriptor-declared one).  ``declared_environment_id`` is the identity
        that account must declare about itself; a mismatch is refused -- a run
        never borrows another environment's account.  ``allow_uncreated_account``
        permits the named account to be created by the coming boot when it does
        not exist yet (a real fresh account, not a partial directory); every
        other check stays exactly as strict.
        """
        errors: list[str] = []
        recovered: list[str] = []

        if declared_environment_id is not None and (
                not isinstance(declared_environment_id, str)
                or not declared_environment_id.strip()):
            raise ValueError("declared_environment_id must be a non-empty string")

        root_discovery = discover_ledger_accounts(self.root)
        available_accounts = tuple(
            account.namespace for account in root_discovery.accounts)
        discovery = discover_ledger_accounts(self.root, namespace)
        if namespace is not None:
            resolution = "explicit"
        elif discovery.ambiguous:
            resolution = "ambiguous"
        elif discovery.accounts:
            resolution = "discovered"
        else:
            resolution = "none"

        if discovery.ambiguous:
            names = ",".join(account.namespace for account in discovery.accounts)
            errors.append(
                f"ledger namespace is ambiguous ({names}); pass an explicit namespace")
        if discovery.explicit_missing:
            missing = discovery.explicit_missing[0]
            environment = (
                f" for environment {declared_environment_id!r}"
                if declared_environment_id is not None else "")
            leftovers = (() if not allow_uncreated_account
                         else _account_leftovers(self.root, missing))
            if allow_uncreated_account and not leftovers:
                # The run's own declared account does not exist yet: this boot
                # creates it.  There is nothing of ours to reconcile; other
                # accounts on the root are reported, never used as ours.
                resolution = "declared_genesis"
            elif leftovers:
                errors.append(
                    f"ledger namespace {missing!r}{environment} exists but carries "
                    f"no ledger account (found {list(leftovers)!r}); refusing to "
                    "treat a partial account directory as a fresh account; "
                    f"accounts on this root: {list(available_accounts)!r}")
            else:
                errors.append(
                    f"ledger namespace {missing!r} was not found{environment}; "
                    f"accounts on this root: {list(available_accounts)!r}")

        accounts = discovery.accounts
        selected = accounts if len(accounts) == 1 else ()
        resolved_namespace = accounts[0].namespace if len(accounts) == 1 else namespace
        account_present = bool(selected)
        account_environment_id: str | None = None
        account_ledger_id: str | None = None

        if selected:
            account = selected[0]
            identity = account_identity(account)
            account_environment_id = identity.environment_id
            account_ledger_id = identity.ledger_id
            if (declared_environment_id is not None
                    and identity.declared
                    and identity.environment_id != declared_environment_id):
                # The account is self-consistent but belongs to another
                # environment: adopting it would attribute another
                # environment's predictions to this run.  Refuse, loudly.
                errors.append(
                    f"ledger account {account.namespace!r} declares environment "
                    f"{identity.environment_id!r} but this run is environment "
                    f"{declared_environment_id!r}; refusing to borrow or substitute "
                    "another environment's ledger account; "
                    f"accounts on this root: {list(available_accounts)!r}")
            checkpoint = account.path / "checkpoint.json"
            if not checkpoint.is_file():
                errors.append(f"ledger {account.namespace!r} has no checkpoint.json")
            else:
                try:
                    payload = json.loads(checkpoint.read_text(encoding="utf-8"))
                    recovered = [
                        str(entry["prediction_id"])
                        for entry in payload.get("entries", ())
                        if entry.get("lifecycle_state") == "PENDING"
                    ]
                except Exception as exc:
                    errors.append(f"checkpoint {account.namespace}: {type(exc).__name__}: {exc}")

        event_locations = discover_event_locations(self.root, selected)
        event_scan = scan_events(event_locations)
        errors.extend(event_scan.errors)

        episode_scan = scan_episodes(
            self.root / "episodes", event_scan.event_ids, event_scan.environment_ids)
        errors.extend(episode_scan.errors)

        status = "BLOCKED" if errors else "READY"
        return RecoveryReport(
            status=status,
            recovered_prediction_ids=tuple(recovered),
            verified_event_count=event_scan.valid,
            verified_episode_count=episode_scan.verified,
            errors=tuple(errors),
            ledger_namespace=resolved_namespace,
            namespace_resolution=resolution,
            corrupt_event_count=event_scan.corrupt,
            corrupt_episode_count=episode_scan.corrupt,
            event_layouts=tuple(sorted(event_scan.layouts)),
            available_accounts=available_accounts,
            account_present=account_present,
            account_environment_id=account_environment_id,
            account_ledger_id=account_ledger_id,
        )
