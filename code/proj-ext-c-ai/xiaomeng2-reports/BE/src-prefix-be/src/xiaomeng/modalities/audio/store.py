"""Integrity-checked raw-audio episode storage for acoustic learning."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from xiaomeng.environments.screen_contracts import AudioPacket
from .features import N_MELS, extract_features

_FEATURE_VERSION = "mel80-f0-energy-v1"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


@dataclass(frozen=True)
class AcousticEpisode:
    episode_id: str
    start_mono_ns: int
    end_mono_ns: int
    sample_rate: int
    pcm_ref: str
    feature_ref: str
    manifest_ref: str
    pcm_sha256: str
    feature_sha256: str
    manifest_sha256: str
    feature_version: str
    frame_count: int


class AcousticEpisodeStore:
    """Stores 16 kHz PCM/features atomically and validates their full manifest."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def store(self, packet: AudioPacket) -> AcousticEpisode:
        if not _SAFE_ID.fullmatch(packet.episode_id):
            raise ValueError("episode_id must use only letters, digits, dot, underscore, or hyphen")
        if packet.sample_rate != 16_000:
            raise ValueError("acoustic episode storage requires 16000 Hz PCM")
        pcm_sha = hashlib.sha256(packet.pcm.tobytes()).hexdigest()
        identity = f"{packet.episode_id}:{packet.start_mono_ns}:{packet.end_mono_ns}:{packet.sample_rate}:{pcm_sha}:{_FEATURE_VERSION}"
        artifact_stem = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        pcm_path = self._path(f"{artifact_stem}.npy")
        feature_path = self._path(f"{artifact_stem}.npz")

        existing = self._find_episode(packet.episode_id)
        if existing is not None:
            if (existing.start_mono_ns, existing.end_mono_ns, existing.sample_rate, existing.pcm_sha256) != (
                packet.start_mono_ns, packet.end_mono_ns, packet.sample_rate, pcm_sha
            ):
                raise ValueError("episode_id is already bound to a different immutable recording")
            self.verify(existing)
            return existing

        mel, f0, energy = extract_features(packet.pcm, packet.sample_rate)
        self._atomic_numpy_save(pcm_path, packet.pcm)
        self._atomic_npz_save(feature_path, mel=mel, f0=f0, energy=energy)
        feature_sha = self._sha_file(feature_path)
        manifest = {
            "episode_id": packet.episode_id,
            "start_mono_ns": packet.start_mono_ns,
            "end_mono_ns": packet.end_mono_ns,
            "sample_rate": packet.sample_rate,
            "pcm_ref": str(pcm_path),
            "feature_ref": str(feature_path),
            "pcm_sha256": pcm_sha,
            "feature_sha256": feature_sha,
            "feature_version": _FEATURE_VERSION,
            "frame_count": int(len(energy)),
        }
        canonical = self._canonical_manifest(manifest)
        manifest_sha = hashlib.sha256(canonical).hexdigest()
        manifest_path = self._path(f"{manifest_sha}.json")
        self._atomic_bytes_save(manifest_path, canonical)
        episode = self._episode_from_manifest(manifest_path)
        self.verify(episode)
        return episode

    def verify(self, episode: AcousticEpisode) -> None:
        manifest_path = self._existing_path(episode.manifest_ref)
        if manifest_path.suffix != ".json":
            raise RuntimeError("acoustic manifest path is invalid")
        raw = manifest_path.read_bytes()
        manifest_sha = hashlib.sha256(raw).hexdigest()
        if manifest_sha != episode.manifest_sha256 or manifest_path.stem != manifest_sha:
            raise RuntimeError("acoustic manifest hash mismatch")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError("acoustic manifest is invalid") from error
        if self._canonical_manifest(payload) != raw:
            raise RuntimeError("acoustic manifest is not canonical")
        expected = self._episode_from_payload(payload, manifest_path)
        if expected != episode:
            raise RuntimeError("acoustic manifest does not match episode identity")
        pcm_path = self._existing_path(episode.pcm_ref)
        feature_path = self._existing_path(episode.feature_ref)
        pcm = np.load(pcm_path, allow_pickle=False).astype(np.float32)
        if hashlib.sha256(pcm.tobytes()).hexdigest() != episode.pcm_sha256:
            raise RuntimeError("acoustic PCM hash mismatch")
        if self._sha_file(feature_path) != episode.feature_sha256:
            raise RuntimeError("acoustic feature hash mismatch")
        if episode.feature_version != _FEATURE_VERSION:
            raise RuntimeError("acoustic feature version mismatch")
        with np.load(feature_path, allow_pickle=False) as features:
            if set(features.files) != {"mel", "f0", "energy"}:
                raise RuntimeError("acoustic feature schema mismatch")
            mel, f0, energy = features["mel"], features["f0"], features["energy"]
            if mel.ndim != 2 or mel.shape[1] != N_MELS or len(f0) != len(mel) or len(energy) != len(mel):
                raise RuntimeError("acoustic feature dimensions mismatch")
            if len(energy) != episode.frame_count or not (np.isfinite(mel).all() and np.isfinite(f0).all() and np.isfinite(energy).all()):
                raise RuntimeError("acoustic feature content mismatch")

    def load_features(self, episode: AcousticEpisode) -> dict[str, np.ndarray]:
        self.verify(episode)
        with np.load(episode.feature_ref, allow_pickle=False) as features:
            return {key: np.array(features[key], copy=True) for key in features.files}

    @staticmethod
    def load_pcm(episode: AcousticEpisode) -> np.ndarray:
        path = Path(episode.pcm_ref)
        if not path.is_file():
            raise RuntimeError("acoustic PCM artifact is missing")
        pcm = np.load(path, allow_pickle=False).astype(np.float32)
        if hashlib.sha256(pcm.tobytes()).hexdigest() != episode.pcm_sha256:
            raise RuntimeError("acoustic PCM hash mismatch")
        return pcm

    def _find_episode(self, episode_id: str) -> AcousticEpisode | None:
        for manifest_path in self.root.glob("*.json"):
            episode = self._episode_from_manifest(manifest_path)
            if episode.episode_id == episode_id:
                return episode
        return None

    def _episode_from_manifest(self, path: Path) -> AcousticEpisode:
        raw = path.read_bytes()
        manifest_sha = hashlib.sha256(raw).hexdigest()
        if path.stem != manifest_sha:
            raise RuntimeError("acoustic manifest filename does not match content hash")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError("acoustic manifest is invalid") from error
        if self._canonical_manifest(payload) != raw:
            raise RuntimeError("acoustic manifest is not canonical")
        return self._episode_from_payload(payload, path)

    def _episode_from_payload(self, payload: dict, manifest_path: Path) -> AcousticEpisode:
        required = {
            "episode_id", "start_mono_ns", "end_mono_ns", "sample_rate", "pcm_ref",
            "feature_ref", "pcm_sha256", "feature_sha256", "feature_version", "frame_count",
        }
        if set(payload) != required:
            raise RuntimeError("acoustic manifest schema mismatch")
        return AcousticEpisode(
            episode_id=str(payload["episode_id"]),
            start_mono_ns=int(payload["start_mono_ns"]),
            end_mono_ns=int(payload["end_mono_ns"]),
            sample_rate=int(payload["sample_rate"]),
            pcm_ref=str(payload["pcm_ref"]),
            feature_ref=str(payload["feature_ref"]),
            manifest_ref=str(manifest_path),
            pcm_sha256=str(payload["pcm_sha256"]),
            feature_sha256=str(payload["feature_sha256"]),
            manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            feature_version=str(payload["feature_version"]),
            frame_count=int(payload["frame_count"]),
        )

    @staticmethod
    def _canonical_manifest(payload: dict) -> bytes:
        return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def _path(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if path.parent != self.root:
            raise RuntimeError("artifact path escaped storage root")
        return path

    def _existing_path(self, value: str) -> Path:
        path = Path(value).resolve()
        if path.parent != self.root or not path.is_file():
            raise RuntimeError("acoustic artifact is missing or outside storage root")
        return path

    @staticmethod
    def _sha_file(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def _atomic_numpy_save(path: Path, value: np.ndarray) -> None:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as handle:
            temp = Path(handle.name)
        try:
            np.save(temp, value)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    @staticmethod
    def _atomic_npz_save(path: Path, **arrays: np.ndarray) -> None:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
            temp = Path(handle.name)
        try:
            np.savez_compressed(temp, **arrays)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    @staticmethod
    def _atomic_bytes_save(path: Path, payload: bytes) -> None:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".json", delete=False) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            temp = Path(handle.name)
        try:
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
