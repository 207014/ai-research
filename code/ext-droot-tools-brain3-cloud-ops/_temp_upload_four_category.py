from __future__ import annotations

import json
import os
import posixpath
import queue
import threading
import time
from pathlib import Path

import paramiko

LOCAL_ROOT = Path(r"D:\语料\四类预训练语料_最终整理")
REMOTE_ROOT = "/root/autodl-tmp/brain3_corpora/four_category_final_20261016"
HOST = "<cloud-host>"
PORT = 0
USER = "root"
KEY_PATH = r"D:\brain3_cloud_migration\<cloud-key>"
WORKERS = 4
CHUNK = 4 * 1024 * 1024
PROGRESS_PATH = Path(r"D:\brain3_cloud_migration\four_category_upload_progress.json")


def file_priority(p: Path):
    rel_path = p.relative_to(LOCAL_ROOT)
    rel = rel_path.as_posix()
    name = p.name
    meta = (
        name in {"训练白名单.json", "分类总清单.json", "00_四阶段课程训练总表.json", "README_怎么训练.txt"}
        or "manifest" in name.lower()
        or "报告" in name
        or "质检" in name
        or "审计" in name
        or "说明" in name
    )
    blocked = any(
        part.startswith("98_")
        or part.startswith("99_")
        or "勿训练" in part
        or "评测污染" in part
        or "教师来源不透明" in part
        for part in rel_path.parts
    )
    group = 0 if meta else (2 if blocked else 1)
    return (group, 0 if meta else -p.stat().st_size, rel)


files = [p for p in LOCAL_ROOT.rglob("*") if p.is_file()]
files.sort(key=file_priority)
TOTAL_BYTES = sum(p.stat().st_size for p in files)
TOTAL_FILES = len(files)
work_q: queue.Queue[Path] = queue.Queue()
for path in files:
    work_q.put(path)

lock = threading.Lock()
state = {
    "schema": "brain3-corpus-upload/v2",
    "local_root": str(LOCAL_ROOT),
    "remote_root": REMOTE_ROOT,
    "total_files": TOTAL_FILES,
    "total_bytes": TOTAL_BYTES,
    "completed_files": 0,
    "completed_bytes": 0,
    "skipped_files": 0,
    "active": {},
    "errors": [],
    "started_unix": time.time(),
    "updated_unix": time.time(),
    "status": "running",
}
stop_progress = threading.Event()


def save_progress():
    with lock:
        snapshot = dict(state)
        snapshot["active"] = dict(state["active"])
        snapshot["errors"] = list(state["errors"][-20:])
        snapshot["updated_unix"] = time.time()
        elapsed = max(0.001, snapshot["updated_unix"] - snapshot["started_unix"])
        snapshot["average_mib_s"] = snapshot["completed_bytes"] / elapsed / (1024 * 1024)
        snapshot["percent"] = 100.0 * snapshot["completed_bytes"] / max(1, snapshot["total_bytes"])
    tmp = PROGRESS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, PROGRESS_PATH)


def progress_loop():
    while not stop_progress.wait(3):
        save_progress()
    save_progress()


def connect():
    key = paramiko.Ed25519Key.from_private_key_file(KEY_PATH)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        HOST,
        port=PORT,
        username=USER,
        pkey=key,
        timeout=20,
        banner_timeout=20,
        auth_timeout=20,
    )
    transport = client.get_transport()
    if transport is not None:
        transport.set_keepalive(20)
    return client, client.open_sftp()


def mkdirs(sftp, path: str):
    current = ""
    for part in path.strip("/").split("/"):
        current += "/" + part
        try:
            sftp.stat(current)
        except OSError:
            try:
                sftp.mkdir(current)
            except OSError:
                pass


def remote_size(sftp, path: str):
    try:
        return int(sftp.stat(path).st_size)
    except OSError:
        return None


def upload_one(worker_id: int, sftp, local: Path):
    rel = local.relative_to(LOCAL_ROOT).as_posix()
    final = posixpath.join(REMOTE_ROOT, rel)
    partial = final + ".part"
    size = local.stat().st_size
    mkdirs(sftp, posixpath.dirname(final))

    existing = remote_size(sftp, final)
    if existing == size:
        with lock:
            state["completed_files"] += 1
            state["completed_bytes"] += size
            state["skipped_files"] += 1
        return
    if existing is not None:
        sftp.remove(final)

    offset = remote_size(sftp, partial) or 0
    if offset > size:
        sftp.remove(partial)
        offset = 0

    with lock:
        state["active"][str(worker_id)] = {"file": rel, "bytes": offset, "size": size}
        state["completed_bytes"] += offset

    mode = "r+b" if offset else "wb"
    with local.open("rb", buffering=0) as src, sftp.open(partial, mode) as dst:
        dst.set_pipelined(True)
        if offset:
            src.seek(offset)
            dst.seek(offset)
        while offset < size:
            data = src.read(min(CHUNK, size - offset))
            if not data:
                break
            dst.write(data)
            offset += len(data)
            with lock:
                state["completed_bytes"] += len(data)
                state["active"][str(worker_id)] = {"file": rel, "bytes": offset, "size": size}
        dst.flush()

    if offset != size:
        raise IOError(f"short upload: {rel}: {offset} != {size}")
    sftp.rename(partial, final)
    with lock:
        state["completed_files"] += 1
        state["active"].pop(str(worker_id), None)


def worker(worker_id: int):
    client = None
    sftp = None
    while True:
        try:
            local = work_q.get_nowait()
        except queue.Empty:
            break

        attempts = 0
        while True:
            attempts += 1
            try:
                if client is None or sftp is None:
                    client, sftp = connect()
                    mkdirs(sftp, REMOTE_ROOT)
                upload_one(worker_id, sftp, local)
                break
            except Exception as exc:
                with lock:
                    state["errors"].append(
                        {"file": str(local), "attempt": attempts, "error": repr(exc), "unix": time.time()}
                    )
                    state["active"].pop(str(worker_id), None)
                try:
                    if sftp is not None:
                        sftp.close()
                    if client is not None:
                        client.close()
                except Exception:
                    pass
                client = None
                sftp = None
                if attempts >= 8:
                    work_q.task_done()
                    raise
                time.sleep(min(30, 2**attempts))
        work_q.task_done()

    try:
        if sftp is not None:
            sftp.close()
        if client is not None:
            client.close()
    except Exception:
        pass


def main():
    if not LOCAL_ROOT.is_dir():
        raise SystemExit(f"missing local root: {LOCAL_ROOT}")

    progress_thread = threading.Thread(target=progress_loop, daemon=True)
    progress_thread.start()
    threads = [threading.Thread(target=worker, args=(i,), daemon=False) for i in range(WORKERS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    with lock:
        state["status"] = "complete" if state["completed_files"] == TOTAL_FILES else "failed"
        state["finished_unix"] = time.time()
        state["active"].clear()
    stop_progress.set()
    progress_thread.join(timeout=5)
    save_progress()
    print(
        json.dumps(
            {key: state[key] for key in (
                "status", "total_files", "completed_files", "total_bytes", "completed_bytes", "skipped_files"
            )},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
