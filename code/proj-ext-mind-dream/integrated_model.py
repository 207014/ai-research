from __future__ import annotations

import os
import tempfile
import time
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class IntegratedModel(nn.Module):
    """One recurrent state and one evolving weight map for prediction and thought."""

    def __init__(
        self,
        width: int = 1024,
        credit_horizon: int = 128,
        device: str = "auto",
    ):
        super().__init__()
        if width < 32 or credit_horizon < 2:
            raise ValueError("width must be >= 32 and credit_horizon >= 2")
        self.width = width
        self.credit_horizon = credit_horizon
        self._device_label = ""

        # The constant 1 is part of the input vector, so this is the only
        # learned object: one matrix that evolves state and predicts together.
        self.transition = nn.Parameter(torch.empty(width + 257, 2 * width + 256))
        self.device = self._select_device(device)
        self.to(self.device)
        nn.init.normal_(self.transition, mean=0.0, std=(2.0 / (3 * width + 513)) ** 0.5)
        self._state = torch.zeros((1, width), device=self.device)
        self._logits = self._predict(self._state)
        self._updates = 0

    @staticmethod
    def _devices():
        devices = [("cpu", torch.device("cpu"), None)]
        if torch.cuda.is_available():
            devices.append(("cuda/rocm", torch.device("cuda"), None))
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            devices.append(("xpu", torch.device("xpu"), None))
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            devices.append(("mps", torch.device("mps"), None))
        try:
            import torch_directml
            devices.append(("directml", torch_directml.device(), torch_directml))
        except (ImportError, RuntimeError, OSError):
            pass
        return devices

    @staticmethod
    def _sync(device: torch.device):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "xpu":
            torch.xpu.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()
        else:
            torch.empty((), device=device).item()

    def _select_device(self, requested: str) -> torch.device:
        candidates = self._devices()
        if requested != "auto":
            def matches(entry):
                name, dev, _ = entry
                if requested in (name, str(dev)):
                    return True
                try:
                    want = torch.device(requested)
                except (RuntimeError, TypeError):
                    return False
                if want.type == dev.type and (want.index is None or want.index == (dev.index or 0)):
                    return True
                return want.type == "privateuseone" and dev.type == "privateuseone"
            selected = next((entry for entry in candidates if matches(entry)), None)
            if selected is None:
                raise RuntimeError(f"requested device is unavailable: {requested}")
            candidates = [selected]

        input_width = self.width + 257
        output_width = 2 * self.width + 256
        steps = min(self.credit_horizon, 24)
        timings = []
        for name, dev, _ in candidates:
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    weight = torch.empty((input_width, output_width), device=dev, requires_grad=True)
                    nn.init.normal_(weight, std=(2.0 / (input_width + output_width)) ** 0.5)
                    state0 = torch.zeros((1, self.width), device=dev)
                    ids = torch.randint(0, 256, (steps,), device=dev)
                    values = (ids[:, None] == torch.arange(256, device=dev)[None, :]).to(torch.float32)

                    def run():
                        state = state0
                        logits = None
                        losses = []
                        constant = torch.ones((1, 1), device=dev)
                        for i in range(steps):
                            joined = torch.cat((state, values[i:i + 1], constant), dim=-1)
                            z, candidate, logits = (joined @ weight).split(
                                (self.width, self.width, 256), dim=-1
                            )
                            losses.append(F.cross_entropy(logits.float(), ids[i:i + 1]))
                            z = torch.sigmoid(z)
                            state = z * state + (1.0 - z) * torch.tanh(candidate)
                        loss = torch.stack(losses).mean()
                        loss.backward()
                        weight.grad = None
                        return loss

                    run()
                    self._sync(dev)
                    started = time.perf_counter()
                    loss = run()
                    self._sync(dev)
                    loss.item()
                    elapsed = time.perf_counter() - started
                    used_cpu_fallback = any("fall back on the CPU" in str(w.message) for w in caught)
                    if not used_cpu_fallback:
                        timings.append((elapsed, name, dev))
            except (RuntimeError, NotImplementedError, AttributeError):
                continue
        if not timings:
            raise RuntimeError("no available device supports the complete recurrent update")
        _, self._device_label, device = min(timings, key=lambda row: row[0])
        return device

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        if hasattr(self, "_state"):
            self._state = fn(self._state)
            self._logits = fn(self._logits)
            self.device = self._state.device
        return self

    @property
    def execution_device(self) -> str:
        return self._device_label

    @property
    def parameter_count(self) -> int:
        return self.transition.numel()

    def _map(self, state: torch.Tensor, value: torch.Tensor):
        constant = torch.ones((state.shape[0], 1), dtype=state.dtype, device=state.device)
        joined = torch.cat((state, value, constant), dim=-1)
        z, candidate, logits = (joined @ self.transition).split(
            (self.width, self.width, 256), dim=-1
        )
        z = torch.sigmoid(z)
        next_state = z * state + (1.0 - z) * torch.tanh(candidate)
        return next_state, logits

    def _predict(self, state: torch.Tensor):
        empty_input = torch.zeros((state.shape[0], 256), dtype=state.dtype, device=state.device)
        _, logits = self._map(state, empty_input)
        return logits

    def forward(self, state: torch.Tensor | None = None) -> torch.Tensor:
        """Return next-byte logits at the current continuous thought state."""
        return self._predict(self._state if state is None else state)

    def _update_from_real(self, values: list[int]) -> torch.Tensor:
        state = self._state
        logits = self._logits
        ids = torch.tensor(values, dtype=torch.long, device=self.device)
        inputs = (ids[:, None] == torch.arange(256, device=self.device)[None, :]).to(self.transition.dtype)
        losses = []

        # Exact reverse credit through this contiguous real trajectory window.
        for i in range(len(values)):
            losses.append(F.cross_entropy(logits.float(), ids[i:i + 1]))
            state, logits = self._map(state, inputs[i:i + 1])
        loss = torch.stack(losses).mean()
        self.transition.grad = None
        loss.backward()

        gradient = self.transition.grad
        grad_rms = gradient.square().mean().sqrt()
        weight_rms = self.transition.detach().square().mean().sqrt()
        uncertainty = loss.detach() / (loss.detach() + 5.545177)
        # A dimension- and trajectory-scaled normalized gradient; no moment
        # store, replay store, or separately evolving optimizer state.
        relative_step = uncertainty / ((self.width + 257) * len(values)) ** 0.5
        update_scale = relative_step * weight_rms / (grad_rms + 1e-12)
        with torch.no_grad():
            self.transition.add_(gradient * -update_scale)
        self._updates += 1
        self._state = state.detach()
        self._logits = self._predict(self._state).detach()
        return loss.detach()

    def observe(self, data: bytes | bytearray | memoryview) -> float | None:
        """Real incoming bytes change this same matrix through their actual path."""
        values = list(bytes(data))
        if not values:
            return None
        losses = []
        for start in range(0, len(values), self.credit_horizon):
            losses.append(self._update_from_real(values[start:start + self.credit_horizon]))
        return float(torch.stack(losses).mean())

    def think(self, steps: int = 1) -> bytes:
        """Continue internal thought; a later real arrival can credit this live trajectory."""
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        thoughts = []
        state, logits = self._state, self._logits
        for _ in range(steps):
            probabilities = F.softmax(logits.float(), dim=-1)
            thoughts.append(probabilities.argmax(dim=-1))
            state, logits = self._map(state, probabilities)
        self._state, self._logits = state.detach(), logits.detach()
        if not thoughts:
            return b""
        return bytes(torch.cat(thoughts).detach().to("cpu").tolist())

    def generate(self, count: int, temperature: float = 0.8) -> bytes:
        """Emit bytes and evolve the same state with a straight-through trajectory."""
        if count < 0 or temperature <= 0:
            raise ValueError("count must be nonnegative and temperature positive")
        generated = []
        state, logits = self._state, self._logits
        symbols = torch.arange(256, device=self.device)[None, :]
        for _ in range(count):
            probabilities = F.softmax(logits.float() / temperature, dim=-1)
            token = torch.multinomial(probabilities, 1)
            generated.append(token)
            hard = (token.reshape(-1, 1) == symbols).to(probabilities.dtype)
            value = hard + probabilities - probabilities.detach()
            state, logits = self._map(state, value)
        self._state, self._logits = state.detach(), logits.detach()
        if not generated:
            return b""
        return bytes(torch.cat(generated, dim=0).detach().to("cpu").reshape(-1).tolist())

    def save(self, path: str | os.PathLike[str]) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "transition": self.transition.detach().to("cpu"),
            "state": self._state.detach().to("cpu"),
            "logits": self._logits.detach().to("cpu"),
            "updates": self._updates,
            "config": {"width": self.width, "credit_horizon": self.credit_horizon},
        }
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            torch.save(state, temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def restore(self, path: str | os.PathLike[str]) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != {"width": self.width, "credit_horizon": self.credit_horizon}:
            raise ValueError("checkpoint dimensions do not match this model")
        with torch.no_grad():
            self.transition.copy_(state["transition"])
        self._state = state["state"].to(self.device)
        self._logits = state["logits"].to(self.device)
        self._updates = int(state["updates"])
