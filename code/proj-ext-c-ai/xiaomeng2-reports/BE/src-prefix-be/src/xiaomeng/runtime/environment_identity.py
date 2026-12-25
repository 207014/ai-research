"""Environment identity derived from observable target facts.

The desktop runtime historically recorded ``environment_id="desktop"`` for every
window, so an unseen application was indistinguishable from the one already
known.  That breaks transfer evidence in both directions:

* a relabelled window would look like a *different* environment even though the
  subject transferred nothing (false positive), and
* two genuinely different applications looked like the *same* environment, so
  transfer could never be observed (false negative).

Environment identity must therefore come from what the subject can actually
observe about its body target -- never from a fixed label.  It is deliberately
kept separate from *subject* identity: the subject is one continuing being, and
moving between environments must not fork a second subject
(``SubjectLedgerBoundary`` owns subject identity).

This module contains only validation and canonicalisation, so it can be unit
tested without any window, device, or capture backend.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Mapping

ENVIRONMENT_SCHEMA = "xiaomeng-environment-v1"

# The observable capture surfaces a body can be bound to.  These are body
# surfaces, not task names: a game, an editor and a terminal bound to the same
# window are the same environment as far as identity is concerned.
CAPTURE_SCOPES = ("desktop", "display", "window", "region")

_UNSAFE = re.compile(r"[^a-z0-9]+")


def _text(value: object, name: str, *, optional: bool = False) -> str | None:
    if value is None:
        if optional:
            return None
        raise ValueError(f"{name} is required")
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    stripped = value.strip()
    if not stripped:
        if optional:
            return None
        raise ValueError(f"{name} cannot be empty")
    return stripped


def _slug(value: str | None, *, fallback: str) -> str:
    if value is None:
        return fallback
    cleaned = _UNSAFE.sub("-", value.lower()).strip("-")
    return cleaned or fallback


def _observable(value: str | None, name: str) -> str | None:
    """Reject values that cannot be a real, observable target identifier.

    A body may carry a placeholder before the operating system resolves the
    actual target (for example ``<title-bound>``).  Such a marker is not an
    observation of the world, so it must never become an environment identity:
    doing so would collapse every unresolved target into one "environment" and
    make transfer impossible to observe.

    The test is structural rather than a list of known strings, so it keeps
    holding for placeholders that do not exist yet.
    """
    if value is None:
        return None
    if "<" in value or ">" in value:
        raise ValueError(
            f"{name} is a placeholder, not an observable target identifier")
    if value.startswith("$") or value.startswith("%"):
        raise ValueError(
            f"{name} is a template, not an observable target identifier")
    return value


def environment_identity(
    *,
    capture_scope: str,
    process: str | None = None,
    window_title: str | None = None,
    display_id: str | None = None,
    region: tuple[int, int, int, int] | None = None,
    target_hwnd: int | None = None,
) -> str:
    """Return a stable, observable environment identity.

    The identity is a canonical digest over the *observable* binding facts of
    the body target.  It is stable across restarts of the same target and
    differs between genuinely different targets, and it cannot be changed by
    relabelling alone because the observable facts are part of the digest.

    ``target_hwnd`` is intentionally *excluded* from the digest: a window
    handle changes when the same application window is reopened, and the
    environment should remain the same one.
    """
    scope = _text(capture_scope, "capture_scope")
    if scope not in CAPTURE_SCOPES:
        raise ValueError(f"capture_scope must be one of {CAPTURE_SCOPES}")

    process_name = _observable(_text(process, "process", optional=True), "process")
    title = _observable(_text(window_title, "window_title", optional=True), "window_title")
    display = _observable(_text(display_id, "display_id", optional=True), "display_id")

    if region is not None:
        if (not isinstance(region, tuple) or len(region) != 4
                or any(type(value) is not int for value in region)
                or region[2] <= 0 or region[3] <= 0):
            raise ValueError("region must be (x, y, width, height) positive ints")

    if scope == "window" and process_name is None and title is None:
        raise ValueError("window scope requires an observable process or title")
    if scope == "display" and display is None:
        raise ValueError("display scope requires an observable display id")
    if scope == "region" and region is None:
        raise ValueError("region scope requires an observable region")

    facts: Mapping[str, object] = {
        "schema": ENVIRONMENT_SCHEMA,
        "capture_scope": scope,
        "process": None if process_name is None else process_name.lower(),
        "window_title": title,
        "display_id": display,
        "region": None if region is None else list(region),
    }
    canonical = json.dumps(facts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    label_parts = [scope]
    if process_name is not None:
        label_parts.append(_slug(process_name, fallback="process"))
    elif title is not None:
        label_parts.append(_slug(title, fallback="window"))
    elif display is not None:
        label_parts.append(_slug(display, fallback="display"))
    elif region is not None:
        label_parts.append(f"{region[2]}x{region[3]}")
    return f"env-{'-'.join(label_parts)}-{digest[:16]}"


__all__ = ["CAPTURE_SCOPES", "ENVIRONMENT_SCHEMA", "environment_identity"]
