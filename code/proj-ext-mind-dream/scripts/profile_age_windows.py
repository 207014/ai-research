"""#43 evidence: which functions' per-call cost grows with age.
One life; cProfile only the early window [20,40) and the late window [140,160);
compare per-call cumulative/total time per function. Output: tmp/probe_age_growth.json
Usage: python scripts/profile_age_windows.py (same scenario as scripts/profile_life.py)"""
import cProfile
import json
import pstats
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from mind_seed import GoalSpec  # noqa: E402
from mind_seed.core import SeedCore  # noqa: E402
from mind_seed.gate import GateError  # noqa: E402
from mind_seed.organ import CharacterOrgan  # noqa: E402
from mind_seed.runtime import SeedRuntime  # noqa: E402

OUT = root / "tmp" / "probe_age_dir"
WINDOWS = {"early": (20, 40), "late": (140, 160)}
shutil.rmtree(OUT, ignore_errors=True)
rt = SeedRuntime.local(SeedCore(), CharacterOrgan(), checkpoint_dir=str(OUT), budget=1e9)
rt.set_goal(GoalSpec.feedback(), authority="owner")
profiles = {name: cProfile.Profile() for name in WINDOWS}
text = b"AB"
for i in range(160):
    active = [name for name, (lo, hi) in WINDOWS.items() if lo <= i < hi]
    for name in active:
        profiles[name].enable()
    byte = text[i % len(text)]
    rt.receive(payload=[byte], authority="owner")
    record = rt.tick()
    actions = record["actions"]
    emitted = (sum(1 << b for b in range(8) if actions.get(f"write.bit.{b}", -1.0) > 0.0)
               if actions.get("write.present", -1.0) > 0.0 else None)
    rt.feedback(f"r{i}", record["command_id"], 1 if emitted == byte else -1,
                authority="owner", trial_feedbacks=2)
    rt.think(clocks=4)
    if i % 8 == 7 and rt.growth_trial is None:
        try:
            rt.develop(trial_feedbacks=2)
        except GateError:
            pass
    for name in active:
        profiles[name].disable()
rows = {}
for name, prof in profiles.items():
    stats = pstats.Stats(prof).stats
    total = sum(tt for (_, _, tt, _, _) in stats.values())
    rows[name] = {"total_s": total, "funcs": {
        f"{Path(f[0]).name}:{f[1]} {f[2]}": (nc, tt, ct) for f, (cc, nc, tt, ct, _) in stats.items()}}
early, late = rows["early"]["funcs"], rows["late"]["funcs"]
growth = []
for key in set(early) | set(late):
    e, l = early.get(key, (0, 0.0, 0.0)), late.get(key, (0, 0.0, 0.0))
    growth.append({"func": key, "early_calls": e[0], "late_calls": l[0],
                   "early_tt": round(e[1], 4), "late_tt": round(l[1], 4),
                   "delta_tt": round(l[1] - e[1], 4),
                   "early_ct": round(e[2], 4), "late_ct": round(l[2], 4),
                   "delta_ct": round(l[2] - e[2], 4),
                   "late_over_early_tt_per_call": (round((l[1] / l[0]) / (e[1] / e[0]), 3)
                                                   if e[0] and l[0] and e[1] else None)})
report = {"windows": WINDOWS,
          "early_total_s": rows["early"]["total_s"], "late_total_s": rows["late"]["total_s"],
          "by_delta_tottime": sorted(growth, key=lambda r: -r["delta_tt"])[:30],
          "by_delta_cumtime": sorted(growth, key=lambda r: -r["delta_ct"])[:40]}
(root / "tmp" / "probe_age_growth.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
shutil.rmtree(OUT, ignore_errors=True)
print("early", round(report["early_total_s"], 2), "late", round(report["late_total_s"], 2))
