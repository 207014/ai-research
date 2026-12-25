"""Build and freeze the Foundation controlled-competency battery.

This writes a held-out instrument. It never touches training data, the plan, or the
checkpoint, and it refuses to write a partial battery: if any contract check fails,
nothing lands on disk.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3 import foundation_competency as fc  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="re-check the frozen battery's hashes without rebuilding",
    )
    args = parser.parse_args()

    if args.verify_only:
        items, manifest = fc.load_battery()
        print(
            json.dumps(
                {
                    "battery_sha256": manifest["battery_sha256"],
                    "scored_items": len(items),
                    "counts": manifest["counts"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    manifest = fc.write_battery()
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
