"""Predict-only measurement on isolated copies, never on the living subject.

All evaluators use tick(adapt=False, traces=False) + learn(update=False). Hidden
state advances continuously; parameters, structures and growth policy must not.
Selection data is selection-contaminated, never renamed final-test. Scores are
finite-sample observations, not promises of language or mathematical understanding.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import operator
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from seed.core import SeedCore
from seed.organ import CharacterOrgan
from seed.persist import load_state

WORLD = ROOT / "work/world"
EVAL_BYTES = 2048
SPEC = CharacterOrgan().describe()
NEUTRAL_ACT = {key: -1.0 for key in SPEC.action_limits}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_shas():
    paths = list((ROOT / "seed").glob("*.py")) + [
        ROOT / "scripts" / name for name in (
            "world_eval.py", "world_train.py", "build_world.py", "curriculum_train.py",
            "real_train.py", "long_train.py")]
    return {str(path.resolve()): digest(path.read_bytes()) for path in sorted(paths)}


def same_path(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or (a.exists() and b.exists() and a.samefile(b))


def append_record(path, label, record):
    line = label + " " + json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
    print(line, flush=True)


def byte_obs(byte):
    # Time wires are held neutral in controlled measurement (judge/eval); real
    # life perceives them from the organ clock (charter §10).
    return {f"read.bit.{i}": 1.0 if byte & (1 << i) else -1.0
            for i in range(8)} | {"read.present": 1.0,
                                   "read.clock": -1.0, "read.silence": -1.0}


def predicted_byte(predictions):
    return sum(1 << bit for bit in range(8)
               if predictions.get(f"read.bit.{bit}", -1.0) > 0)


def predict_pair(core, current, target):
    predictions, _ = core.tick(
        byte_obs(current), traces=False, adapt=False,
        action_limits=SPEC.action_limits, action_values=SPEC.action_values)
    core.learn(byte_obs(target), update=False)
    return predicted_byte(predictions)


def char_spans(data):
    """Complete valid UTF-8 spans only; do not re-encode replacement characters."""
    i = 0
    while i < len(data):
        byte = data[i]
        length = (1 if byte < 0x80 else 2 if 0xC2 <= byte <= 0xDF
                  else 3 if 0xE0 <= byte <= 0xEF else 4 if 0xF0 <= byte <= 0xF4 else 0)
        if not length:
            i += 1
            continue
        if i + length > len(data):
            break
        try:
            data[i:i + length].decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            i += 1
            continue
        yield i, i + length - 1
        i += length


def exact_metrics(data, correct, bit_ok=None):
    n = len(correct) - 1
    spans = [(start, end) for start, end in char_spans(data[:n + 1]) if start > 0]
    byte_ok = sum(correct[1:])
    char_ok = sum(all(correct[start:end + 1]) for start, end in spans)
    result = {"byte_correct": byte_ok, "n": n,
              "byte_exact": byte_ok / n if n else None,
              "char_correct": char_ok, "characters": len(spans),
              "char_exact": char_ok / len(spans) if spans else None}
    if bit_ok is not None:
        result.update(bit_correct=bit_ok, bits=8 * n,
                      bit_acc=bit_ok / (8 * n) if n else None)
    return result


def seed_eval(state, data, n=EVAL_BYTES):
    core = SeedCore.from_state_dict(state)
    m = max(0, min(n, len(data) - 1))
    correct, bit_ok = [False] * (m + 1), 0
    for i in range(m):
        got = predict_pair(core, data[i], data[i + 1])
        correct[i + 1] = got == data[i + 1]
        bit_ok += 8 - (got ^ data[i + 1]).bit_count()
    return exact_metrics(data, correct, bit_ok)


def ngram_eval(train, data, order, n=EVAL_BYTES):
    if order < 1:
        raise ValueError("ngram order must be positive")
    counts = collections.defaultdict(collections.Counter)
    for i in range(len(train) - order):
        counts[train[i:i + order]][train[i + order]] += 1
    fallback = collections.Counter(train)
    common = fallback.most_common(1)[0][0] if fallback else 0
    m = max(0, min(n, len(data) - 1))
    correct = [False] * (m + 1)
    for i in range(m):
        table = counts.get(data[max(0, i + 1 - order):i + 1])
        got = table.most_common(1)[0][0] if table else common
        correct[i + 1] = got == data[i + 1]
    return exact_metrics(data, correct)


def arithmetic_eval(state, cases):
    """Whole answer INCLUDING newline, teacher-forced; no first-digit proxy.

    True preceding answer bytes are supplied, so this does not measure free-run
    generation. The checker recomputes from operands, independently of stored
    generator answers. Question boundaries do not reset the clone's hidden state.
    """
    stream, spans, ids = bytearray(), [], []
    operations = {"+": operator.add, "-": operator.sub, "*": operator.mul}
    for case in cases:
        answer = str(operations[case["op"]](case["a"], case["b"]))
        prefix = f"{case['a']}{case['op']}{case['b']}="
        if case["answer"] != answer or case["prefix"] != prefix:
            raise ValueError("arithmetic answer/prefix failed independent validation")
        stream.extend(prefix.encode("ascii"))
        start = len(stream)
        stream.extend((answer + "\n").encode("ascii"))
        spans.append((start, len(stream)))
        ids.append(case["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("repeated arithmetic question in evaluation")
    core = SeedCore.from_state_dict(state)
    correct = [False] * len(stream)
    for i in range(len(stream) - 1):
        correct[i + 1] = predict_pair(core, stream[i], stream[i + 1]) == stream[i + 1]
    whole = sum(all(correct[start:end]) for start, end in spans)
    return {"mode": "teacher-forced", "includes_terminator": True,
            "whole_correct": whole, "questions": len(spans),
            "whole_answer_exact": whole / len(spans) if spans else None,
            "answer_bytes": sum(end - start for start, end in spans),
            "question_ids": ids, "data_sha256": digest(bytes(stream))}


def read_pool(world, role):
    if role not in ("selection", "test"):
        raise ValueError("evaluation role must be selection or test")
    world = Path(world).resolve()
    manifest_path = world / "stats.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    modern = manifest.get("schema") == 2
    if role == "test" and not modern:
        raise ValueError("no independent final-test provenance; existing val is selection data")
    name = role if (world / f"{role}.txt").exists() else "val"
    if role == "test" and name != "test":
        raise ValueError("missing final-test pool; never fall back to val")
    data_path = world / f"{name}.txt"
    lang_path = world / f"{name}_lang.txt"
    math_path = world / f"{name}_math.jsonl"
    data = data_path.read_bytes()
    language = lang_path.read_bytes() if lang_path.exists() else data
    math_raw = math_path.read_bytes() if math_path.exists() else b""
    if modern:
        for path, raw in ((data_path, data), (lang_path, language), (math_path, math_raw)):
            entry = manifest["files"].get(path.name, {})
            if entry.get("sha256") != digest(raw) or entry.get("role") != role:
                raise ValueError(f"pool provenance mismatch: {path}")
        for field in ("item_sha256", "math_ids"):
            pools = [set(manifest["pools"][split][field]) for split in ("train", "selection", "test")]
            if any(pools[i] & pools[j] for i in range(3) for j in range(i)):
                raise ValueError(f"overlapping pools: {field}")
    cases = [json.loads(line) for line in math_raw.decode("utf-8").splitlines() if line.strip()]
    if any(case.get("split") != role for case in cases):
        raise ValueError("arithmetic question assigned to the wrong pool")
    return {"data": data, "language": language, "math": cases,
            "path": str(data_path), "sha256": digest(data),
            "language_sha256": digest(language), "math_sha256": digest(math_raw),
            "role": role, "provenance": "three-pool manifest" if modern else "legacy selection; no final-test claim"}


def load_frozen(reference):
    path = Path(reference["path"])
    if digest(path.read_bytes()) != reference["sha256"]:
        raise ValueError("frozen origin changed; refusing an invented baseline")
    state = load_state(path)
    if state is None:
        raise FileNotFoundError(path)
    return state["core"]


def main(world_dir=WORLD, *, save_path=None, role="test", n=EVAL_BYTES, output_path=None):
    world = Path(world_dir).resolve()
    save = Path(save_path).resolve() if save_path else world / "subject.json"
    state = load_state(save)
    if state is None:
        raise FileNotFoundError(save)
    progress = state.get("progress", {}).get("world")
    if not progress:
        raise ValueError("missing training offset/frozen provenance; migrate with world_train first")
    train_path = Path(progress["file"]["path"])
    train = train_path.read_bytes()
    if digest(train) != progress["file"]["sha256"]:
        raise ValueError("training source changed")
    seen = progress["seen_offset"]
    if type(seen) is not int or not 0 <= seen <= len(train):
        raise ValueError("invalid seen train-prefix budget")
    pool = read_pool(world, role)
    frozen = load_frozen(progress["frozen"])
    output = Path(output_path).resolve() if output_path else world / "eval.jsonl"
    protected = [save, progress["frozen"]["path"], train_path, world / "stats.json"]
    protected.extend(world / f"{split}{suffix}" for split in ("train", "selection", "test", "val")
                     for suffix in (".txt", "_lang.txt", "_math.jsonl"))
    if any(same_path(output, path) for path in protected):
        raise ValueError("evaluation output aliases a subject, snapshot or dataset")
    rows = {"seed_trained": seed_eval(state["core"], pool["language"], n),
            "seed_frozen_start": seed_eval(frozen, pool["language"], n)}
    for order in (1, 2, 3):
        rows[f"ngram_order{order}"] = ngram_eval(train[:seen], pool["language"], order, n)
    rows["math_trained"] = arithmetic_eval(state["core"], pool["math"])
    rows["math_frozen_start"] = arithmetic_eval(frozen, pool["math"])
    result = {"status": "evaluated", "role": role, "selection_contaminated": role == "selection",
              "source_sha256": source_shas(), "subject_path": str(save),
              "subject_sha256": digest(save.read_bytes()), "subject_step": state["step"],
              "frozen": progress["frozen"], "start": progress["start"],
              "train_sha256": digest(train), "train_prefix_bytes": seen,
              "train_prefix_sha256": digest(train[:seen]),
              "baseline_budget": "ngram sees exactly the current-world prefix observed by seed (includes next-byte targets, excludes unread feed)",
              "prior_experience": "seed may have earlier-life experience; ngram does not; not equal lifetime-compute evidence",
              "pool": {k: v for k, v in pool.items() if k not in ("data", "language", "math")},
              "rows": rows, "claim": "finite teacher-forced measurements only; no generalization guarantee"}
    append_record(output, "EVAL", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=Path, default=WORLD)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--role", choices=("selection", "test"), default="test")
    parser.add_argument("--bytes", type=int, default=EVAL_BYTES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.world, save_path=args.save, role=args.role, n=args.bytes, output_path=args.output)
