"""Download a large Hub/Xet file with verified HTTP ranges via curl.exe."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import requests


CHUNK_SIZE = 64 * 1024 * 1024


def resolve_size(source: str) -> int:
    last_error = ""
    for attempt in range(1, 9):
        try:
            response = requests.head(
                source,
                allow_redirects=False,
                timeout=(30, 60),
                headers={"Accept": "application/octet-stream"},
            )
            if 300 <= response.status_code < 400:
                value = response.headers.get("X-Linked-Size")
            else:
                response.raise_for_status()
                value = response.headers.get("Content-Length")
            if value:
                return int(value)
            last_error = "Hub did not return a file size"
        except Exception as error:  # transient Hub/CDN errors are common
            last_error = str(error)
        if attempt < 8:
            import time
            time.sleep(min(10, attempt))
    raise RuntimeError(last_error)


def state_path(output: Path) -> Path:
    return output.with_name(output.name + ".curl-ranges.json")


def load_done(path: Path, total: int, chunk_size: int) -> set[int]:
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("total") != total or data.get("chunk_size") != chunk_size:
            return set()
        return {int(item) for item in data.get("done", [])}
    except (OSError, ValueError, TypeError):
        return set()


def save_done(path: Path, total: int, chunk_size: int, done: set[int]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(
            {"total": total, "chunk_size": chunk_size, "done": sorted(done)},
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    os.replace(temp, path)


def fetch_chunk(source: str, chunk_path: Path, start: int, end: int) -> tuple[int, Path]:
    expected = end - start + 1
    if chunk_path.exists() and chunk_path.stat().st_size == expected:
        return expected, chunk_path
    chunk_path.unlink(missing_ok=True)
    command = [
        "curl.exe",
        "-sS",
        "-L",
        "--fail",
        "--retry",
        "8",
        "--retry-delay",
        "3",
        "--retry-all-errors",
        "--connect-timeout",
        "30",
        "--max-time",
        "180",
        "--range",
        f"{start}-{end}",
        "--output",
        str(chunk_path),
        source,
    ]
    last_error = ""
    for _ in range(3):
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode == 0 and chunk_path.exists():
            actual = chunk_path.stat().st_size
            if actual == expected:
                return actual, chunk_path
            last_error = f"range returned {actual} bytes, expected {expected}"
        else:
            last_error = (result.stderr or result.stdout or "curl failed").strip()
        chunk_path.unlink(missing_ok=True)
    raise RuntimeError(f"chunk {start}-{end} failed: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    args = parser.parse_args()

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    chunk_size = max(16 * 1024 * 1024, args.chunk_size)
    total = resolve_size(args.url)
    count = (total + chunk_size - 1) // chunk_size
    part = output.with_name(output.name + ".parallel.part")
    state = state_path(output)
    chunks_dir = output.parent / (output.name + ".chunks")
    chunks_dir.mkdir(exist_ok=True)

    if not part.exists() or part.stat().st_size != total:
        with part.open("wb") as handle:
            handle.truncate(total)
        state.unlink(missing_ok=True)
    done = load_done(state, total, chunk_size)
    print(f"total={total} bytes, chunks={count}, completed={len(done)}", flush=True)

    pending: list[tuple[int, int, int, Path]] = []
    for index in range(count):
        start = index * chunk_size
        end = min(total, start + chunk_size) - 1
        temp = chunks_dir / f"{index:04d}.part"
        expected = end - start + 1
        if index in done and temp.exists():
            temp.unlink(missing_ok=True)
        if index not in done:
            pending.append((index, start, end, temp))

    workers = max(1, min(args.workers, 16))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(fetch_chunk, args.url, temp, start, end): (index, start, end, temp)
            for index, start, end, temp in pending
        }
        for future in concurrent.futures.as_completed(futures):
            index, start, end, temp = futures[future]
            try:
                _, chunk = future.result()
                with part.open("r+b") as handle, chunk.open("rb") as source:
                    handle.seek(start)
                    shutil.copyfileobj(source, handle, length=4 * 1024 * 1024)
                if chunk.stat().st_size != end - start + 1:
                    raise RuntimeError("temporary range file size changed")
                chunk.unlink(missing_ok=True)
                done.add(index)
                save_done(state, total, chunk_size, done)
                print(f"chunk {index + 1}/{count} complete ({len(done)}/{count})", flush=True)
            except Exception as error:
                print(str(error), file=sys.stderr, flush=True)
                return 2

    if len(done) != count or part.stat().st_size != total:
        raise RuntimeError("parallel range download did not complete")
    if output.exists():
        invalid = output.with_name(output.name + ".invalid")
        invalid.unlink(missing_ok=True)
        os.replace(output, invalid)
    os.replace(part, output)
    state.unlink(missing_ok=True)
    try:
        chunks_dir.rmdir()
    except OSError:
        pass
    print(f"complete: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
