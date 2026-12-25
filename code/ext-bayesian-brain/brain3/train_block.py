"""Bounded tensor helpers used by the single Brain3 training pipeline.

This module is not a training entrypoint.  Public training is only
`train_current.ps1 -> brain3.pretraining`.
"""
from __future__ import annotations

import numpy as np
import torch

from .block_lm import Brain3BlockLM

DENSE_LM_CHUNK_TOKENS = 4095
DENSE_LM_MAX_LOGIT_ELEMENTS = 4095 * 32000
CUDA_DENSE_LM_MAX_LOGIT_ELEMENTS = 2048 * 128000


def bounded_dense_chunk_tokens(vocab_size: int, requested: int, *,
                               logit_elements: int = DENSE_LM_MAX_LOGIT_ELEMENTS) -> int:
    if vocab_size < 1 or requested < 1 or logit_elements < 1:
        raise ValueError("invalid dense vocabulary/chunk size")
    return min(requested, max(1, logit_elements // vocab_size))


def dense_lm_chunk_tokens(model, requested=DENSE_LM_CHUNK_TOKENS):
    """Measured CUDA32 execution budget; preserve the local 16GB ceiling."""
    device = model.lm_head.weight.device
    budget = DENSE_LM_MAX_LOGIT_ELEMENTS
    if device.type == 'cuda' and torch.cuda.get_device_properties(device).total_memory >= 30*2**30:
        budget = CUDA_DENSE_LM_MAX_LOGIT_ELEMENTS
    return bounded_dense_chunk_tokens(model.config.vocab_size, requested, logit_elements=budget)


def get_device(force_cpu: bool = False):
    if force_cpu:
        return torch.device("cpu")
    try:
        import torch_directml
        return torch_directml.device()
    except Exception:
        return torch.device("cpu")


def _to_device(batch_np: np.ndarray, device) -> torch.Tensor:
    """Copy a bounded mmap slice into writable owned RAM before device transfer."""
    owned = np.array(batch_np, dtype=np.int64, order="C", copy=True)
    return torch.from_numpy(owned).to(device)


def dense_lm_streamed_backward(
    model: Brain3BlockLM,
    tokens: torch.Tensor,
    *,
    chunk_tokens: int = DENSE_LM_CHUNK_TOKENS,
    labels: torch.Tensor | None = None,
    weight: float = 1.0,
) -> torch.Tensor:
    """Exact dense CE/backprop with bounded temporary vocabulary logits.

    ``labels=None`` is the Foundation contract (every next token supervised and
    the denominator is the raw token count).  Dialogue training passes a label
    tensor with -100 at masked positions; the denominator is then the number of
    supervised targets, so the returned value is still a per-supervised-token
    cross entropy.
    """
    if not torch.is_grad_enabled():
        raise RuntimeError("streamed backward must run with autograd enabled")
    if tokens.ndim != 2 or tokens.shape[1] < 2 or chunk_tokens < 1:
        raise ValueError("invalid dense chunk input")
    if labels is not None and labels.shape != tokens.shape:
        raise ValueError("labels must match tokens")
    chunk_tokens = dense_lm_chunk_tokens(model, chunk_tokens)
    states = model.encode_causal_sequence(tokens)
    features = states[:, :-1, :].reshape(-1, states.shape[-1])
    if labels is None:
        targets = tokens[:, 1:].reshape(-1)
        count = targets.numel()
    else:
        targets = labels[:, 1:].reshape(-1)
        count = max(1, int((targets >= 0).sum()))
    detached = features.detach().requires_grad_(True)
    measured = features.new_zeros(())
    for start in range(0, targets.numel(), chunk_tokens):
        end = min(start + chunk_tokens, targets.numel())
        logits = model.lm_head(detached[start:end])
        loss = torch.nn.functional.cross_entropy(
            logits,
            targets[start:end],
            reduction="sum",
            ignore_index=-100,
        ) / count
        weighted = loss * float(weight)
        weighted.backward()
        measured = measured + weighted.detach()
    if features.requires_grad:
        if detached.grad is None:
            raise RuntimeError("missing exact state gradient")
        features.backward(detached.grad)
    return measured.detach()


@torch.no_grad()
def dense_lm_streamed_eval_nll(
    model: Brain3BlockLM,
    tokens: torch.Tensor,
    *,
    chunk_tokens: int = DENSE_LM_CHUNK_TOKENS,
    labels: torch.Tensor | None = None,
) -> tuple[float, int]:
    """Exact dense evaluation NLL with bounded temporary vocabulary logits."""
    if tokens.ndim != 2 or tokens.shape[1] < 2 or chunk_tokens < 1:
        raise ValueError("invalid eval token block")
    if labels is not None and labels.shape != tokens.shape:
        raise ValueError("labels must match tokens")
    chunk_tokens = dense_lm_chunk_tokens(model, chunk_tokens)
    states = model.encode_causal_sequence(tokens)
    features = states[:, :-1, :].reshape(-1, states.shape[-1])
    if labels is None:
        targets = tokens[:, 1:].reshape(-1)
        count = targets.numel()
    else:
        targets = labels[:, 1:].reshape(-1)
        count = max(1, int((targets >= 0).sum()))
    nll = 0.0
    for start in range(0, targets.numel(), chunk_tokens):
        end = min(start + chunk_tokens, targets.numel())
        logits = model.lm_head(features[start:end])
        nll += float(
            torch.nn.functional.cross_entropy(
                logits,
                targets[start:end],
                reduction="sum",
                ignore_index=-100,
            ).detach().cpu()
        )
    return nll, count


__all__ = ["DENSE_LM_CHUNK_TOKENS", "get_device", "_to_device", "dense_lm_streamed_backward", "dense_lm_streamed_eval_nll"]
