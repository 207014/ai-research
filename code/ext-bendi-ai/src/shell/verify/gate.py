# -*- coding: utf-8 -*-
"""三值判定 + 验证记录 schema（D2 §1/§4 唯一定义）。
同一概念只有一个名字：VERIFIED / FAILED / UNRESOLVED，禁止别名。
"""
import hashlib
import time
import uuid

VERIFIED = "VERIFIED"
FAILED = "FAILED"
UNRESOLVED = "UNRESOLVED"
VERDICTS = (VERIFIED, FAILED, UNRESOLVED)

RAW_MAX = 65536


class MissingFingerprintError(ValueError):
    pass


def fingerprint_of(text):
    if isinstance(text, str):
        text = text.encode("utf-8")
    return hashlib.sha256(text).hexdigest()


def make_record(task_id, fingerprint, gate, verdict, raw_output="",
                prediction=None, producer="unknown", candidate_id=None):
    if not fingerprint:
        raise MissingFingerprintError("缺 object_fingerprint：拒收，不是警告")
    if verdict not in VERDICTS:
        raise ValueError("非法 verdict: " + str(verdict))
    if gate not in (1, 2, 3):
        raise ValueError("gate 只能是 1/2/3")
    return {
        "record_id": uuid.uuid4().hex,
        "task_id": task_id,
        "object_fingerprint": fingerprint,
        "gate": gate,
        "verdict": verdict,
        "raw_output": (raw_output or "")[:RAW_MAX],
        "prediction": prediction,
        "created_at": time.time(),
        "settled_at": None,
        "producer": producer,
        "candidate_id": candidate_id,
    }


def validate_record(rec):
    for f in ("record_id", "task_id", "object_fingerprint", "gate", "verdict", "created_at", "producer"):
        if f not in rec or rec[f] is None:
            raise ValueError("缺字段: " + f)
    if not rec["object_fingerprint"]:
        raise MissingFingerprintError("缺 object_fingerprint：拒收")
    if rec["verdict"] not in VERDICTS:
        raise ValueError("非法 verdict")
    if rec["gate"] not in (1, 2, 3):
        raise ValueError("非法 gate")
    return True
