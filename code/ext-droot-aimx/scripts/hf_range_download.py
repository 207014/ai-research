"""Reliable ranged downloader for Hugging Face Xet-backed large files.

The normal Hub URL is resolved again when a signed CDN URL expires. Every
chunk is checked against Content-Range before it is written at a fixed offset,
so reconnects cannot append a duplicate model body.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import requests


CHUNK_SIZE = 64 * 1024 * 1024
READ_SIZE = 4 * 1024 * 1024


def resolve_signed_url(source: str) -> tuple[str, int]:
    response = requests.head(
        source,
        allow_redirects=False,
        timeout=(30, 60),
        headers={"Accept": "application/octet-stream"},
    )
    if 300 <= response.status_code < 400:
        signed = response.headers.get("Location")
        if not signed:
            raise RuntimeError("Hub returned a redirect without Location")
        total = int(response.headers.get("X-Linked-Size", "0"))
        if total <= 0:
            raise RuntimeError("Hub did not return X-Linked-Size")
        return signed, total
    response.raise_for_status()
    total = int(response.headers.get("Content-Length", "0"))
    if total <= 0:
        raise RuntimeError("Hub did not return a usable file size")
    return source, total


def load_state(path: Path, total: int, chunks: int, chunk_size: int) -> set[int]:
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("total") != total or data.get("chunk_size") != chunk_size:
            return set()
        return {int(i) for i in data.get("done", []) if 0 <= int(i) < chunks}
    except (OSError, ValueError, TypeError):
        return set()


def save_state(path: Path, total: int, chunk_size: int, done: set[int]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "total": total,
        "chunk_size": chunk_size,
        "done": sorted(done),
        "updated": time.time(),
    }
    temp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(temp, path)


def parse_content_range(value: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value.strip())
    if not match:
        raise RuntimeError(f"Invalid Content-Range: {value!r}")
    return tuple(int(group) for group in match.groups())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    args = parser.parse_args()

    chunk_size = max(4 * 1024 * 1024, args.chunk_size)

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_name(output.name + ".part")
    state_path = output.with_name(output.name + ".ranges.json")

    signed, total = resolve_signed_url(args.url)
    chunks = (total + chunk_size - 1) // chunk_size
    if not part.exists() or part.stat().st_size != total:
        with part.open("wb") as handle:
            handle.truncate(total)
        state_path.unlink(missing_ok=True)
    done = load_state(state_path, total, chunks, chunk_size)
    print(f"total={total} bytes, chunks={chunks}, completed={len(done)}", flush=True)

    for index in range(chunks):
        if index in done:
            continue
        start = index * chunk_size
        end = min(total, start + chunk_size) - 1
        for attempt in range(1, 13):
            try:
                # Refresh the signed Xet URL for every chunk.  This avoids
                # reusing a CDN URL whose short expiry or range token has
                # become stale while a large file is downloading.
                signed, _ = resolve_signed_url(args.url)
                response = requests.get(
                    signed,
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "Accept-Encoding": "identity",
                    },
                    timeout=(30, 180),
                )
                if response.status_code != 206:
                    raise RuntimeError(f"expected HTTP 206, got {response.status_code}")
                got_start, got_end, got_total = parse_content_range(
                    response.headers.get("Content-Range", "")
                )
                if (got_start, got_end, got_total) != (start, end, total):
                    raise RuntimeError(
                        f"range mismatch: asked {start}-{end}/{total}, "
                        f"got {got_start}-{got_end}/{got_total}"
                    )
                expected = end - start + 1
                written = len(response.content)
                with part.open("r+b") as handle:
                    handle.seek(start)
                    handle.write(response.content)
                if written != expected:
                    raise RuntimeError(f"short chunk: {written} != {expected}")
                done.add(index)
                save_state(state_path, total, chunk_size, done)
                percent = 100.0 * sum(
                    min(chunk_size, total - i * chunk_size) for i in done
                ) / total
                print(
                    f"chunk {index + 1}/{chunks} complete; "
                    f"progress={percent:.2f}%",
                    flush=True,
                )
                break
            except Exception as error:
                if attempt == 12:
                    print(f"chunk {index} failed permanently: {error}", file=sys.stderr)
                    return 2
                print(
                    f"chunk {index} attempt {attempt} failed: {error}; retrying",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(min(30, attempt * 2))
        else:
            return 2

    if part.stat().st_size != total:
        raise RuntimeError("final .part size mismatch")
    if output.exists():
        bad = output.with_name(output.name + ".invalid")
        bad.unlink(missing_ok=True)
        os.replace(output, bad)
    os.replace(part, output)
    state_path.unlink(missing_ok=True)
    print(f"complete: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
