"""§11:82 whole-life event profile, one report: per-event wall vs age, all develop
calls, cohort birth, state-branch growth, category split, key-function counts,
per-field refreeze, cold JIT, peak memory.
Usage: python scripts/profile_life.py [rounds] [report-name] | cold | warm
(report is written to tmp/<report-name>; evidence copies live in
work/theory_pass_20261112/perf_evidence_20261115/)"""
import cProfile
import json
import os
import pstats
import shutil
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
OUT = root / "tmp" / "prof_life_dir"
BUCKETS = 8


def first_think():
    t0 = time.perf_counter()
    from mind_seed.core import SeedCore
    from mind_seed.organ import CharacterOrgan
    from mind_seed.runtime import SeedRuntime
    t1 = time.perf_counter()
    rt = SeedRuntime.local(SeedCore(), CharacterOrgan())
    rt.think()
    t2 = time.perf_counter()
    rt.think()
    t3 = time.perf_counter()
    print(json.dumps({"import_s": t1 - t0, "first_think_s": t2 - t1, "second_think_s": t3 - t2}))


def branches(rt):
    from mind_seed.schema import canonical_bytes
    view = rt._state_view()
    out = {k: len(canonical_bytes(v)) for k, v in view.items()}
    core = view["core"]
    out.update({"core." + k: len(canonical_bytes(v)) for k, v in core.items()})
    if isinstance(core.get("memory"), dict):
        out.update({"core.memory." + k: len(canonical_bytes(v)) for k, v in core["memory"].items()})
    return out


def life(rounds, timer, sample=None):
    from mind_seed import GoalSpec
    from mind_seed.core import SeedCore
    from mind_seed.gate import GateError
    from mind_seed.organ import CharacterOrgan
    from mind_seed.runtime import SeedRuntime
    shutil.rmtree(OUT, ignore_errors=True)
    rt = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=str(OUT), budget=1e9)
    rt.set_goal(GoalSpec.feedback(), authority="owner")
    skipped, cohort_round = {}, None
    text = b"AB"
    for i in range(rounds):
        byte = text[i % len(text)]
        timer("receive", i, lambda: rt.receive(payload=[byte], authority="owner"))
        record = timer("tick", i, rt.tick)
        actions = record["actions"]
        emitted = (sum(1 << b for b in range(8) if actions.get(f"write.bit.{b}", -1.0) > 0.0)
                   if actions.get("write.present", -1.0) > 0.0 else None)
        value = 1 if emitted == byte else -1
        timer("feedback", i, lambda: rt.feedback(f"r{i}", record["command_id"], value,
                                                 authority="owner", trial_feedbacks=2))
        timer("think4", i, lambda: rt.think(clocks=4))
        if i % 8 == 7:
            if rt.growth_trial is None:
                try:
                    timer("develop_explicit", i, lambda: rt.develop(trial_feedbacks=2))
                except GateError as exc:
                    skipped[str(exc)] = skipped.get(str(exc), 0) + 1
            else:
                skipped["growth trial active"] = skipped.get("growth trial active", 0) + 1
        if cohort_round is None and rt.cohort_baseline is not None:
            cohort_round = i
        if sample is not None:
            sample(rt, i)
    return rt, skipped, cohort_round


def mean(xs):
    return sum(xs) / len(xs) * 1000 if xs else None


def slope_ms_per_round(rows):
    if len(rows) < 2:
        return None
    n = len(rows)
    mx = sum(i for i, _ in rows) / n
    my = sum(dt for _, dt in rows) / n
    var = sum((i - mx) ** 2 for i, _ in rows)
    return 1000 * sum((i - mx) * (dt - my) for i, dt in rows) / var if var else None


def timed_life(rounds):
    import psutil
    from mind_seed.runtime import SeedRuntime
    samples, develops = [], []
    current = {"round": -1}
    original_develop = SeedRuntime.develop

    def counted_develop(self, *args, **kwargs):
        t0 = time.perf_counter()
        result = original_develop(self, *args, **kwargs)
        develops.append({"round": current["round"], "status": (result or {}).get("status"),
                         "ms": 1000 * (time.perf_counter() - t0)})
        return result
    SeedRuntime.develop = counted_develop

    def timer(kind, i, call):
        current["round"] = i
        t0 = time.perf_counter()
        result = call()
        samples.append((kind, i, time.perf_counter() - t0))
        return result
    points = sorted({0, *range(0, rounds, max(1, rounds // BUCKETS)), rounds - 1})
    sizes = {}

    def sample(rt, i):
        if i in points:
            from mind_seed.schema import canonical_bytes
            disk = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
            sizes[i] = {"sequence": rt.sequence, "nodes": rt.core.node_count,
                        "records": len(rt.records), "disk_bytes": disk,
                        "state_bytes": len(canonical_bytes(rt._state_view())), "branches": branches(rt)}
    t0 = time.perf_counter()
    try:
        rt, skipped, cohort_round = life(rounds, timer, sample)
    finally:
        SeedRuntime.develop = original_develop
    wall = time.perf_counter() - t0
    width = max(1, rounds // BUCKETS)
    table = {}
    for kind in sorted({k for k, _, _ in samples}):
        rows = [(i, dt) for k, i, dt in samples if k == kind]
        buckets = [mean([dt for i, dt in rows if b * width <= i < (b + 1) * width])
                   for b in range(BUCKETS)]
        filled = [v for v in buckets if v is not None]
        table[kind] = {"n": len(rows), "mean_ms": mean([dt for _, dt in rows]),
                       "bucket_ms": buckets, "bucket_rounds": width,
                       "last_over_first": filled[-1] / filled[0] if len(filled) > 1 else None,
                       "slope_ms_per_round": slope_ms_per_round(rows)}
    first, last = sizes[min(sizes)]["branches"], sizes[max(sizes)]["branches"]
    growth = sorted(((last.get(k, 0) - first.get(k, 0), k) for k in set(first) | set(last)), reverse=True)
    mem = psutil.Process().memory_info()
    statuses = {}
    for entry in develops:
        statuses[entry["status"]] = statuses.get(entry["status"], 0) + 1
    return {"rounds": rounds, "wall_s": wall, "events": table,
            "develop_all_calls": {"n": len(develops), "mean_ms_inclusive": (
                sum(e["ms"] for e in develops) / len(develops) if develops else None),
                "statuses": statuses, "rounds": [e["round"] for e in develops],
                "note": "includes develop run inside feedback (search=True); overlaps feedback wall"},
            "cohort_baseline_first_round": cohort_round, "skipped_explicit_develop": skipped,
            "sizes": {str(i): {k: v for k, v in s.items() if k != "branches"}
                      for i, s in sorted(sizes.items())},
            "branch_growth_first_to_last": [{"key": k, "delta": d, "first": first.get(k, 0),
                                             "last": last.get(k, 0)} for d, k in growth[:16]],
            "peak_wset_mib": mem.peak_wset / 2 ** 20, "rss_mib": mem.rss / 2 ** 20,
            "rewrite_status_last": (rt.rewrite_status or {}).get("status")}


def category(path, name):
    f = path.replace("\\", "/")
    base = f.rsplit("/", 1)[-1]
    n = name.lower()
    if "/mind_seed/" in f:
        if base in ("kernel.py", "wide.py", "credit.py"):
            return "E"
        if base == "machine.py":
            return "VM"
        if base == "experience.py":
            return "experience"
        if base == "growth_policy.py":
            return "policy"
        if base in ("checkpoint.py", "future.py"):
            return "IO/proof"
        if base == "schema.py":
            return "freeze/hash"
        if n in ("_state_view", "_seal", "__getattr__", "_peek", "_check_state_capacity"):
            return "freeze/hash"
        if base == "core.py":
            if any(k in n for k in ("credit", "eligib", "trace", "propagate", "anchor")):
                return "E"
            if "experience" in n:
                return "experience"
            if any(k in n for k in ("rewrite", "propos", "candidate", "growth", "mutat")):
                return "policy"
            if n in ("clone", "state_dict", "from_state_dict"):
                return "freeze/hash"
            return "core-forward/learn"
        return "shared"
    if base == "copy.py":
        return "freeze/hash"
    return None


KEY_FUNCTIONS = {("core.py", "_state_view"), ("core.py", "from_state_dict"), ("core.py", "clone"),
                 ("credit.py", "collect_credit_roots"), ("checkpoint.py", "commit"),
                 ("runtime.py", "_commit"), ("copy.py", "deepcopy"), ("schema.py", "freeze_json"),
                 ("schema.py", "thaw_json"), ("runtime.py", "_load_growth_baseline"),
                 ("core.py", "experience_observe_action"), ("core.py", "experience_observe_evaluation"),
                 ("machine.py", "execute")}


def profiled_life(rounds):
    prof = cProfile.Profile()
    prof.enable()
    life(rounds, lambda kind, i, call: call())
    prof.disable()
    stats = pstats.Stats(prof).stats
    cats, tops, keys = {}, {}, {}

    def resolve(func, depth=0):
        cat = category(func[0], func[2])
        if cat is not None or depth > 4:
            return {cat or "shared": 1.0}
        callers = stats.get(func, (0, 0, 0, 0, {}))[4]
        total = sum(edge[2] for edge in callers.values()) or 0
        if not total:
            return {"shared": 1.0}
        share = {}
        for caller, edge in callers.items():
            for c, w in resolve(caller, depth + 1).items():
                share[c] = share.get(c, 0) + w * edge[2] / total
        return share
    for func, (cc, nc, tt, ct, callers) in stats.items():
        for c, w in resolve(func).items():
            cats[c] = cats.get(c, 0) + tt * w
            tops.setdefault(c, []).append((tt * w, f"{Path(func[0]).name}:{func[1]} {func[2]}"))
        if (Path(func[0]).name, func[2]) in KEY_FUNCTIONS:
            label = f"{Path(func[0]).name}:{func[1]} {func[2]}"
            keys[label] = {"primitive_calls": cc, "cumulative_s": round(ct, 3)}
    total = sum(cats.values())
    return {"note": "cProfile-inflated; compare shares and counts, not wall",
            "profiled_total_s": total,
            "share": {c: round(v / total, 4) for c, v in sorted(cats.items(), key=lambda x: -x[1])},
            "key_functions": dict(sorted(keys.items(), key=lambda x: -x[1]["cumulative_s"])),
            "top": {c: [(round(t, 3), label) for t, label in sorted(v, reverse=True)[:6]]
                    for c, v in tops.items()}}


def field_refreeze(rounds):
    from mind_seed.core import SeedCore
    from mind_seed.schema import freeze_json
    original = SeedCore._state_view
    per_field, calls = {}, {"cached": 0, "unsealed": 0, "rebuilt": 0, "rebuilt_s": 0.0}

    def probed(self):
        state = self.__dict__
        sealed = state.get("_sealed")
        if sealed is not None and all(state.get(n, v) is v for n, v in sealed.items()):
            calls["cached"] += 1
            return original(self)
        if sealed is None:
            calls["unsealed"] += 1
        else:
            for name, value in sealed.items():
                if name in state and state[name] is not value:
                    owned = state[name]
                    if name in ("nodes", "edges"):
                        owned = [vars(item) for item in owned]
                    t0 = time.perf_counter()
                    freeze_json(owned)
                    entry = per_field.setdefault(name, [0, 0.0])
                    entry[0] += 1
                    entry[1] += time.perf_counter() - t0
        t0 = time.perf_counter()
        view = original(self)
        calls["rebuilt"] += 1
        calls["rebuilt_s"] += time.perf_counter() - t0
        return view
    SeedCore._state_view = probed
    t0 = time.perf_counter()
    try:
        life(rounds, lambda kind, i, call: call())
    finally:
        SeedCore._state_view = original
    return {"note": "instrumented run: each owned field is frozen once more for timing, so wall is inflated",
            "instrumented_wall_s": time.perf_counter() - t0, "view_calls": calls,
            "fields": {name: {"owned_rebuilds": n, "freeze_s": round(s, 3), "per_ms": round(1000 * s / n, 3)}
                       for name, (n, s) in sorted(per_field.items(), key=lambda x: -x[1][1])[:16]}}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "200"
    if mode in ("cold", "warm"):
        first_think()
        raise SystemExit
    rounds = int(mode)
    name = sys.argv[2] if len(sys.argv) > 2 else "prof_life_report.json"
    jit = {}
    for kind in ("cold", "warm"):
        env = {**os.environ, "PYTHONPATH": ""}
        if kind == "cold":
            env["NUMBA_CACHE_DIR"] = str(root / "tmp" / "prof_life_numba_cold")
            shutil.rmtree(env["NUMBA_CACHE_DIR"], ignore_errors=True)
        proc = subprocess.run([sys.executable, __file__, kind], cwd=root, env=env,
                              capture_output=True, encoding="utf-8")
        jit[kind] = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.returncode == 0 else proc.stderr[-800:]
    shutil.rmtree(root / "tmp" / "prof_life_numba_cold", ignore_errors=True)
    report = {"scenario": "SeedCore() default + CharacterOrgan + feedback goal; per round: receive 1 byte, "
                          "tick, feedback +-1 (emitted byte == received byte), think(clocks=4); "
                          "explicit develop every 8 rounds when no trial is active",
              "transfer": "not applicable: mind_seed has no compute-device backend",
              "jit": jit, "timed": timed_life(rounds), "profile": profiled_life(rounds),
              "field_refreeze": field_refreeze(rounds)}
    (root / "tmp" / name).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.rmtree(OUT, ignore_errors=True)
    print(json.dumps({"rounds": rounds, "wall_s": report["timed"]["wall_s"],
                      "events": {k: (v["mean_ms"], v["last_over_first"], v["slope_ms_per_round"])
                                 for k, v in report["timed"]["events"].items()},
                      "develop_all": report["timed"]["develop_all_calls"]["n"],
                      "cohort_first_round": report["timed"]["cohort_baseline_first_round"]}, indent=1))
