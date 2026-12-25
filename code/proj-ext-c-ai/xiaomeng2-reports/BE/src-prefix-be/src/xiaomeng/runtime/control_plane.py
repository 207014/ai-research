"""Operator control plane for the single XiaoMeng subject runtime.

The control plane is intentionally a thin surface over the shared registry
and scheduler.  It does not contain a second agent, policy, memory, or action
loop.  A Tk panel is provided for Windows, while the same API can back a
different UI or an installer-launched tray/floating window.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Mapping

from xiaomeng.events.models import CanonicalEvent, Modality, OrganStatus
from xiaomeng.runtime.continuous_subject import ContinuousSubjectRuntime, SubjectRuntimeSnapshot
from xiaomeng.runtime.organs import OrganRegistry


@dataclass(frozen=True)
class ConversationMessage:
    message_id: str
    role: str
    content: str
    modality: str
    created_wall_time_ns: int
    event_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ControlSnapshot:
    voice_enabled: bool
    runtime: SubjectRuntimeSnapshot | None
    organs: tuple[dict[str, Any], ...]
    messages: tuple[ConversationMessage, ...]
    permissions: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "voice_enabled": self.voice_enabled,
            "runtime": None if self.runtime is None else self.runtime.to_dict(),
            "organs": list(self.organs),
            "messages": [message.to_dict() for message in self.messages],
            "permissions": list(self.permissions),
        }


TextResponder = Callable[[str], str | None]
AudioResponder = Callable[[CanonicalEvent], str | None]


class ControlPlane:
    """Single dialogue, permission, and lifecycle authority."""

    def __init__(
        self,
        *,
        registry: OrganRegistry,
        subject: ContinuousSubjectRuntime | None = None,
        lifecycle: Any | None = None,
        text_responder: TextResponder | None = None,
        audio_responder: AudioResponder | None = None,
        conversation_path: Path | None = None,
        history_limit: int = 200,
    ) -> None:
        if history_limit < 1:
            raise ValueError("history_limit must be positive")
        self.registry = registry
        self.subject = subject
        # Optional bridge to the coordinator-owned language pathway.  The
        # control plane remains a UI surface: it never owns a second language
        # store or response loop.
        self.lifecycle = lifecycle
        self.text_responder = text_responder
        self.audio_responder = audio_responder
        self.conversation_path = None if conversation_path is None else Path(conversation_path)
        if self.conversation_path is not None:
            self.conversation_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_limit = history_limit
        self._lock = RLock()
        self._messages: list[ConversationMessage] = []
        self._voice_enabled = False
        self._load_history()

    @property
    def voice_enabled(self) -> bool:
        with self._lock:
            return self._voice_enabled

    def set_voice_enabled(self, enabled: bool) -> bool:
        """Enable/disable audio dialogue without affecting raw audio sensing."""
        with self._lock:
            self._voice_enabled = bool(enabled)
            return self._voice_enabled

    def send_text(self, content: str) -> ConversationMessage:
        content = str(content).strip()
        if not content:
            raise ValueError("text message cannot be empty")
        user = self._append("user", content, "text")
        response = None
        if self.lifecycle is not None:
            submit = getattr(self.lifecycle, "submit_text_event", None)
            if callable(submit):
                config = getattr(self.lifecycle, "_config", None)
                data_root = getattr(config, "data_root", None)
                generation = str(getattr(config, "generation", "bootstrap"))
                session_id = Path(data_root).name if data_root is not None else "control"
                submit(CanonicalEvent(
                    event_id=user.message_id,
                    session_id=session_id,
                    environment_id="desktop",
                    modality=Modality.TEXT,
                    source="control_plane",
                    monotonic_ns=time.monotonic_ns(),
                    wall_time_ns=time.time_ns(),
                    health=OrganStatus.AVAILABLE,
                    artifact=None,
                    payload={"text": content, "stream_id": "control-dialogue"},
                    generation=generation,
                    permission_scope="text",
                ))
            else:
                ingest = getattr(self.lifecycle, "ingest_language_event", None)
                if callable(ingest):
                    # The event identity is the dialogue message identity, so
                    # a retry cannot grow the internal language state twice.
                    ingest({
                        "event_id": user.message_id,
                        "modality": Modality.TEXT.value,
                        "payload": {"text": content, "stream_id": "control-dialogue"},
                    }, context_refs=(user.message_id,))
            if self.text_responder is None:
                express = getattr(self.lifecycle, "express_language", None)
                if callable(express):
                    response = express(content)
        if response is None and self.text_responder is not None:
            response = self.text_responder(content)
        if response is not None and str(response).strip():
            self._append("subject", str(response).strip(), "text")
        return user

    def receive_audio(self, event: CanonicalEvent) -> ConversationMessage:
        """Feed one real audio event; no transcript is synthesized here."""
        if event.modality is not Modality.AUDIO:
            raise ValueError("voice dialogue requires an AUDIO event")
        if event.health in {OrganStatus.UNAVAILABLE, OrganStatus.DISABLED}:
            raise ValueError("unavailable audio cannot enter dialogue")
        if not self.voice_enabled:
            raise PermissionError("voice dialogue is disabled")
        user = self._append("user", "[audio]", "audio", event.event_id)
        response = self.audio_responder(event) if self.audio_responder else None
        if response is not None and str(response).strip():
            self._append("subject", str(response).strip(), "audio")
        return user

    def set_permission(self, organ_id: str, allowed: bool, *, scope: str | None = None) -> None:
        if allowed:
            self.registry.grant(organ_id, scope)
        else:
            self.registry.revoke(organ_id, scope)

    def attach_organ(self, organ_id: str, provider: Any, *, status: OrganStatus = OrganStatus.AVAILABLE) -> None:
        self.registry.attach(organ_id, provider, status=status)

    def detach_organ(self, organ_id: str, *, reason: str = "operator detached") -> None:
        self.registry.detach(organ_id, reason=reason)

    def pause(self) -> None:
        if self.subject is None:
            raise RuntimeError("no continuous subject is attached")
        self.subject.pause()

    def resume(self) -> None:
        if self.subject is None:
            raise RuntimeError("no continuous subject is attached")
        self.subject.resume()

    def stop(self) -> None:
        if self.subject is None:
            raise RuntimeError("no continuous subject is attached")
        self.subject.stop()

    def snapshot(self) -> ControlSnapshot:
        with self._lock:
            return ControlSnapshot(
                voice_enabled=self._voice_enabled,
                runtime=None if self.subject is None else self.subject.snapshot,
                organs=tuple(item.to_dict() for item in self.registry.snapshot()),
                messages=tuple(self._messages),
                permissions=tuple(item.to_dict() for item in self.registry.permissions_snapshot()),
            )

    def _append(self, role: str, content: str, modality: str, event_id: str | None = None) -> ConversationMessage:
        message = ConversationMessage(
            message_id=f"message-{uuid.uuid4().hex}", role=role, content=content,
            modality=modality, created_wall_time_ns=time.time_ns(), event_id=event_id,
        )
        with self._lock:
            self._messages.append(message)
            if len(self._messages) > self.history_limit:
                self._messages = self._messages[-self.history_limit:]
            if self.conversation_path is not None:
                with self.conversation_path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(json.dumps(message.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
        return message

    def _load_history(self) -> None:
        if self.conversation_path is None or not self.conversation_path.exists():
            return
        try:
            lines = self.conversation_path.read_text(encoding="utf-8").splitlines()
            for line in lines[-self.history_limit:]:
                payload = json.loads(line)
                required = {"message_id", "role", "content", "modality", "created_wall_time_ns", "event_id"}
                if set(payload) != required:
                    continue
                self._messages.append(ConversationMessage(**payload))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            # Corrupt conversation history is not allowed to stop the subject.
            self._messages = []


class TkControlPanel:
    """Optional Windows control panel and always-on-top floating window."""

    def __init__(self, control: ControlPlane, *, title: str = "XiaoMeng") -> None:
        self.control = control
        self.title = title
        self._root: Any | None = None

    def show(self) -> None:
        try:
            import tkinter as tk
            from tkinter import ttk
        except ImportError as exc:
            raise RuntimeError("Tk control panel requires the Windows Python Tk runtime") from exc
        root = tk.Tk()
        self._root = root
        root.title(self.title)
        root.attributes("-topmost", True)
        root.geometry("720x560")

        dialogue = tk.Text(root, height=22, wrap="word", state="disabled")
        dialogue.pack(fill="both", expand=True, padx=8, pady=(8, 4))
        entry = ttk.Entry(root)
        entry.pack(fill="x", padx=8, pady=4)

        def render() -> None:
            snapshot = self.control.snapshot()
            dialogue.configure(state="normal")
            dialogue.delete("1.0", "end")
            for message in snapshot.messages:
                dialogue.insert("end", f"{message.role}: {message.content}\n")
            dialogue.configure(state="disabled")
            dialogue.see("end")

        def send(_event: Any = None) -> None:
            value = entry.get()
            if value.strip():
                self.control.send_text(value)
                entry.delete(0, "end")
                render()

        entry.bind("<Return>", send)
        ttk.Button(root, text="发送", command=send).pack(side="left", padx=8, pady=4)
        voice = tk.BooleanVar(value=self.control.voice_enabled)
        ttk.Checkbutton(root, text="语音", variable=voice, command=lambda: self.control.set_voice_enabled(voice.get())).pack(side="left", padx=4)
        ttk.Button(root, text="暂停", command=self.control.pause).pack(side="left", padx=4)
        ttk.Button(root, text="恢复", command=self.control.resume).pack(side="left", padx=4)
        ttk.Button(root, text="停止", command=self.control.stop).pack(side="left", padx=4)
        render()
        root.after(250, render)
        root.mainloop()


__all__ = ["ConversationMessage", "ControlSnapshot", "ControlPlane", "TkControlPanel"]
