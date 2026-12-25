"""Measure execution refinement on synthetic data against Git, entirely in memory."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True


class GitSource(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Read the exact baseline from Git without retaining a second checkout."""

    def __init__(self, revision):
        self.revision = revision

    def source(self, path):
        return subprocess.check_output(["git", "show", f"{self.revision}:{path}"], cwd=ROOT).decode("utf-8")

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "_execution_baseline" or fullname.startswith("_execution_baseline."):
            return importlib.util.spec_from_loader(fullname, self, is_package=fullname == "_execution_baseline")

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        suffix = module.__name__.split(".", 1)
        path = "mind_seed/__init__.py" if len(suffix) == 1 else "mind_seed/" + suffix[1].replace(".", "/") + ".py"
        exec(compile(self.source(path), f"git:{self.revision}:{path}", "exec"), module.__dict__)


def subject(api, root=None):
    schema = importlib.import_module(api.__name__ + ".schema")
    core = api.SeedCore(api.CoreConfig(event_capacity=8192, encoding_capacity=16777216))
    # A large, lawful synthetic event prefix. Never read the real subject.
    for index in range(2400):
        core.integrate_event(schema.Event(0, "fixture", "observation",
                                         {"index": index, "data": "x" * 2400}, "fixture"))
    return api.SeedRuntime.local(core, api.CharacterOrgan(), checkpoint_dir=root,
                                 budget=100000, goals={"read.present": 1.0})


def persistence(api, root):
    runtime = subject(api, root)
    encoded_size = len(importlib.import_module(api.__name__ + ".schema").canonical_bytes(runtime.state_dict()))
    writes = {"bytes": 0, "replacements": 0}
    replace = os.replace

    def measured_replace(source, destination):
        size = Path(source).stat().st_size
        replace(source, destination)
        writes["bytes"] += size
        writes["replacements"] += 1

    os.replace = measured_replace
    try:
        start = time.perf_counter()
        runtime.save_checkpoint()
        for index in range(8):
            runtime.receive(payload=[65 + index % 2], lesson_id=f"fixture.{index}", authority="owner")
            runtime.tick()
        seconds = time.perf_counter() - start
        digest = runtime.state_digest()
        restored = api.SeedRuntime.local(api.SeedCore(), api.CharacterOrgan(), checkpoint_dir=root)
        start = time.perf_counter()
        assert restored.restore_latest()
        recovery_seconds = time.perf_counter() - start
        assert restored.state_digest() == digest
    finally:
        os.replace = replace
    return {"initial_state_bytes": encoded_size, "lessons": 8, "seconds": seconds,
            "recovery_seconds": recovery_seconds, "same_state_after_recovery": True,
            "complete_state_digest": digest, **writes}


def instructions(api):
    machine = importlib.import_module(api.__name__ + ".machine")
    schema = importlib.import_module(api.__name__ + ".schema")
    code = [["load", 0, "count"], ["const", 1, 1], ["add", 0, 0, 1],
            ["store", "count", 0], ["jump", 0]]
    options = {"context": b"synthetic proof input " * 6241, "fuel": 512}
    calls = [0]
    original = machine._step

    def counted(*args, **kwargs):
        calls[0] += 1
        return original(*args, **kwargs)

    machine._step = counted
    try:
        start = time.perf_counter()
        with machine.ExecutionProof() as producer:
            for _ in range(4):
                result = machine.execute(code, {}, **options)
        produce_seconds = time.perf_counter() - start
        produce_calls = calls[0]
        start = time.perf_counter()
        with machine.ExecutionProof(producer.witnesses) as checker:
            for _ in range(4):
                checked = machine.execute(code, {}, **options)
                assert checked.state == result.state
        check_seconds = time.perf_counter() - start
        check_calls = calls[0] - produce_calls
        assert checker.steps == producer.steps == 2048
    finally:
        machine._step = original
    return {"produce_seconds": produce_seconds, "check_seconds": check_seconds,
            "produce_step_calls": produce_calls, "check_step_calls": check_calls,
            "logical_steps_each": producer.steps,
            "proof_bytes": len(schema.canonical_bytes(producer.witnesses)),
            "machine_state_digest": schema.sha256_json(result.state)}


def future_value(api, source):
    teacher = types.ModuleType(api.__name__ + "_teacher")
    teacher.__file__ = str(ROOT / "scripts" / "teach.py")
    exec(compile(source.replace("from mind_seed", "from " + api.__name__),
                 "git:teacher", "exec"), teacher.__dict__)
    runtime = subject(api)
    teacher.authorize_course(runtime, b"AB")
    runtime.receive(payload=[65], lesson_id="lesson.1", authority="owner")
    runtime.tick()
    record = next(iter(runtime.records.values()))
    score = teacher.actual_score(record["context"]["observations"], record["context"]["actions"])[3]
    runtime.feedback(evaluation_id="evaluation.1", lesson_id="lesson.1", value=score, authority="owner")
    assert api.posterior_bounds(runtime)["status"] == "VALID"
    proposal = runtime.core.propose_rewrite([{"op": "learning", "field": "learning_rate", "value": 0.03}])
    start = time.perf_counter()
    certificate = api.certify_future(runtime, proposal)
    produce_seconds = time.perf_counter() - start
    start = time.perf_counter()
    assert api.check_future(runtime, proposal, certificate) == certificate
    return {"produce_seconds": produce_seconds, "check_seconds": time.perf_counter() - start,
            "keep_bounds": certificate["keep_bounds"], "rewrite_bounds": certificate["rewrite_bounds"],
            "support": certificate["support"], "strict_improvement": certificate["strict_improvement"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    loader = GitSource(args.baseline)
    sys.meta_path.insert(0, loader)
    before = importlib.import_module("_execution_baseline")
    import mind_seed as after
    work = ROOT / "work" / "execution_acceptance"
    work.mkdir(parents=True, exist_ok=True)
    target = Path(args.output)
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [*sorted((ROOT / "mind_seed").glob("*.py")), ROOT / "scripts" / "teach.py"]}
    result = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    if result.get("baseline") != args.baseline or result.get("source_sha256") != source_hashes:
        result = {"baseline": args.baseline, "source_sha256": source_hashes,
                  "subject": "synthetic-only; original subject never loaded", "status": "running"}

    def save():
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if "persistence" not in result:
        with tempfile.TemporaryDirectory(prefix="measure_", dir=work) as directory:
            base = persistence(before, Path(directory) / "before")
            current = persistence(after, Path(directory) / "current")
        assert base["complete_state_digest"] == current["complete_state_digest"]
        result["persistence"] = {"before": base, "after": current,
                                 "speedup": base["seconds"] / current["seconds"],
                                 "write_reduction": base["bytes"] / current["bytes"]}
        save()
    if "instruction_proof" not in result:
        old_vm, new_vm = instructions(before), instructions(after)
        assert old_vm["machine_state_digest"] == new_vm["machine_state_digest"]
        result["instruction_proof"] = {"before": old_vm, "after": new_vm}
        save()
    teacher_source = loader.source("scripts/teach.py")
    if "future_value" not in result:
        old_future, new_future = future_value(before, teacher_source), future_value(after, teacher_source)
        for key in ("keep_bounds", "rewrite_bounds", "support", "strict_improvement"):
            assert old_future[key] == new_future[key]
        result["future_value"] = {"before": old_future, "after": new_future}
    result["status"] = "complete"
    save()
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
