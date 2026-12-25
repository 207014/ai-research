"""Public API for the single Brain3 model and runtime."""
from pathlib import Path

from .block_lm import BlockLMConfig, Brain3BlockLM, ThoughtState
from .continuous import Brain3Runtime, Observation, SpeechStep
from .current_model import current_model_info
from .optim import DMLFriendlyAdamW


def load_current(root=None, *, record_awareness: bool = True) -> Brain3Runtime:
    home = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    return Brain3Runtime.from_current(home, record_awareness=record_awareness)


__all__ = [
    "BlockLMConfig",
    "Brain3BlockLM",
    "ThoughtState",
    "Brain3Runtime",
    "Observation",
    "SpeechStep",
    "DMLFriendlyAdamW",
    "current_model_info",
    "load_current",
]
