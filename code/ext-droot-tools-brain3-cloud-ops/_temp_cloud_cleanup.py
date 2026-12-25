from __future__ import annotations

import os
import stat
from pathlib import PurePosixPath

import paramiko

HOST = "<cloud-host>"
PORT = 0
USER = "root"
KEY = r"D:\brain3_cloud_migration\<cloud-key>"
BASE = PurePosixPath("/root/autodl-tmp")
ROOT = BASE / "brain3"
ARCH = ROOT / "archive" / "cleanup_20261017"

DELETE_DIRS = [
    BASE / "brain3_curated_transfer",
    BASE / "brain3_natural_course15",
    BASE / "brain3_vocabulary_staging",
    BASE / "brain3_sources",
    ROOT / "corpus_batches" / "code_recovery_course7_20261015",
    ROOT / "corpus_batches" / "foundation_core_course5_20261015",
    ROOT / "corpus_batches" / "foundation_core_course6_20261015",
    ROOT / "corpus_batches" / "foundation_english_main_course7_20261015",
    ROOT / "corpus_batches" / "foundation_four_category_course8_20261016",
    ROOT / "corpus_batches" / "foundation_multilingual_course13_20261016",
    ROOT / "corpus_batches" / "foundation_natural_course15_20261016",
    ROOT / "brain3" / "__pycache__",
    ROOT / "tests" / "__pycache__",
    ROOT / ".pytest_cache",
]

DELETE_FILES = [
    BASE / "brain3_context_resume.py",
    BASE / "brain3_overnight.py",
]

ARCHIVE_FILES = {
    ROOT / "corpus_batches" / "code_recovery_course7_20261015" / "tok_meta.json": ARCH / "corpus_meta" / "code_recovery_course7_20261015.tok_meta.json",
    ROOT / "corpus_batches" / "foundation_core_course5_20261015" / "tok_meta.json": ARCH / "corpus_meta" / "foundation_core_course5_20261015.tok_meta.json",
    ROOT / "corpus_batches" / "foundation_core_course6_20261015" / "tok_meta.json": ARCH / "corpus_meta" / "foundation_core_course6_20261015.tok_meta.json",
    ROOT / "corpus_batches" / "foundation_english_main_course7_20261015" / "tok_meta.json": ARCH / "corpus_meta" / "foundation_english_main_course7_20261015.tok_meta.json",
    ROOT / "corpus_batches" / "foundation_four_category_course8_20261016" / "tok_meta.json": ARCH / "corpus_meta" / "foundation_four_category_course8_20261016.tok_meta.json",
    ROOT / "corpus_batches" / "foundation_multilingual_course13_20261016" / "tok_meta.json": ARCH / "corpus_meta" / "foundation_multilingual_course13_20261016.tok_meta.json",
    ROOT / "corpus_batches" / "foundation_natural_course15_20261016" / "tok_meta.json": ARCH / "corpus_meta" / "foundation_natural_course15_20261016.tok_meta.json",
    BASE / "brain3_natural_course15" / "accepted_handoff.json": ARCH / "staging_meta" / "course15_accepted_handoff.json",
    BASE / "brain3_natural_course15" / "retirement.log": ARCH / "staging_meta" / "course15_retirement.log",
    BASE / "brain3_vocabulary_staging" / "accepted_migration.json": ARCH / "staging_meta" / "vocabulary_accepted_migration.json",
    BASE / "brain3_vocabulary_staging" / "calibration_plan.json": ARCH / "staging_meta" / "vocabulary_calibration_plan.json",
    BASE / "brain3_vocabulary_staging" / "next_chinese" / "训练白名单.json": ARCH / "staging_meta" / "vocabulary_next_chinese_whitelist.json",
    BASE / "brain3_vocabulary_staging" / "next_chinese" / "中文来源分层与采样.json": ARCH / "staging_meta" / "vocabulary_next_chinese_sampling.json",
    BASE / "brain3_vocabulary_staging" / "next_chinese" / "admission.json": ARCH / "staging_meta" / "vocabulary_next_chinese_admission.json",
    BASE / "brain3_sources" / "english_additions_20261016" / "upload_receipt.json": ARCH / "staging_meta" / "english_upload_receipt.json",
    BASE / "brain3_sources" / "english_additions_20261016" / "source_manifest.json": ARCH / "staging_meta" / "english_source_manifest.json",
    BASE / "brain3_curated_transfer" / "curated_ingestion_recipe.py": ARCH / "staging_meta" / "curated_ingestion_recipe.py",
}


def exists(sftp, path: PurePosixPath) -> bool:
    try:
        sftp.lstat(str(path))
        return True
    except FileNotFoundError:
        return False


def mkdir_p(sftp, path: PurePosixPath) -> None:
    parts = path.parts
    current = PurePosixPath(parts[0])
    for part in parts[1:]:
        current = current / part
        if not exists(sftp, current):
            sftp.mkdir(str(current))


def copy_small(sftp, src: PurePosixPath, dst: PurePosixPath) -> None:
    if not exists(sftp, src):
        return
    attrs = sftp.lstat(str(src))
    if attrs.st_size > 2 * 1024 * 1024:
        raise RuntimeError(f"refusing to archive unexpectedly large metadata file: {src} {attrs.st_size}")
    mkdir_p(sftp, dst.parent)
    with sftp.open(str(src), "rb") as r:
        data = r.read()
    with sftp.open(str(dst), "wb") as w:
        w.write(data)


def remove_tree(sftp, path: PurePosixPath) -> None:
    if not exists(sftp, path):
        return
    attrs = sftp.lstat(str(path))
    mode = attrs.st_mode
    if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
        sftp.remove(str(path))
        return
    for item in sftp.listdir_attr(str(path)):
        child = path / item.filename
        if stat.S_ISDIR(item.st_mode) and not stat.S_ISLNK(item.st_mode):
            remove_tree(sftp, child)
        else:
            sftp.remove(str(child))
    sftp.rmdir(str(path))


client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, key_filename=KEY,
               allow_agent=False, look_for_keys=False, timeout=15)
sftp = client.open_sftp()

try:
    for src, dst in ARCHIVE_FILES.items():
        copy_small(sftp, src, dst)
    print(f"ARCHIVED {sum(exists(sftp, dst) for dst in ARCHIVE_FILES.values())} metadata files", flush=True)

    for path in DELETE_DIRS:
        if exists(sftp, path):
            print(f"DELETE_DIR {path}", flush=True)
            remove_tree(sftp, path)
    for path in DELETE_FILES:
        if exists(sftp, path):
            print(f"DELETE_FILE {path}", flush=True)
            sftp.remove(str(path))

    cmd = (
        "cd /root/autodl-tmp && "
        "echo '===POST===' && "
        "du -sh brain3/archive/cleanup_20261017 brain3/corpus_batches brain3/checkpoints brain3_corpora 2>/dev/null && "
        "df -h /root/autodl-tmp && "
        "echo '===TRAIN===' && cat brain3/experiments/pretraining/run.lock && "
        "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null || true"
    )
    _, out, err = client.exec_command(cmd, timeout=120)
    print(out.read().decode("utf-8", "replace"), flush=True)
    error = err.read().decode("utf-8", "replace")
    if error:
        print(error, flush=True)
finally:
    sftp.close()
    client.close()
