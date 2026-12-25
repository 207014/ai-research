"""Existing long-run entry, using the same subject and single world teaching loop.

No recycled fixed course, no imposed node/resource cap, and no separate training
implementation. Length only changes the requested forward steps, not seed laws.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.world_train import cli, main as train_world


def main(steps=30000, **kwargs):
    kwargs.setdefault("eval_every", 1000)
    return train_world(steps, **kwargs)


if __name__ == "__main__":
    cli(default_steps=30000, default_eval=1000)
