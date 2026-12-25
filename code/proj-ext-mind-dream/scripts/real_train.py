"""Existing short-run entry, using the single forward-only world teaching loop.

Default is the SAME world subject, not a fresh/cycled toy subject. Old snapshots
are preserved; --save/--source-snapshot is explicit and provenance is validated.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.world_train import cli, main as train_world


def main(steps=5000, **kwargs):
    kwargs.setdefault("eval_every", 500)
    return train_world(steps, **kwargs)


if __name__ == "__main__":
    cli(default_steps=5000, default_eval=500)
