"""Regenerate perf_evidence_20261115/history_limits_extrapolation.json with its
inputs, formulas and results (an EXTRAPOLATION from measured 160-round rates,
not a measurement). Usage: python scripts/history_limits.py"""
import base64
import json
import sys
import zlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from mind_seed.schema import canonical_bytes, capacity_contract  # noqa: E402

evidence = root / "work/theory_pass_20261112/perf_evidence_20261115"
out_path = evidence / "history_limits_extrapolation.json"
life = json.loads((evidence / "life160_final.json").read_text(encoding="utf-8"))["timed"]
growth = {g["key"]: g for g in life["branch_growth_first_to_last"]}

checkpoints = sorted((root / "tmp" / "perf_det_a").glob("checkpoint_*.json"))
if checkpoints:
    events = json.loads(checkpoints[-1].read_text(encoding="utf-8"))["state"]["core"]["events"]
    raw = canonical_bytes(events)
    packed = base64.b64encode(zlib.compress(raw)).decode("ascii")
    sample = {"source": f"tmp/perf_det_a/{checkpoints[-1].name}", "events": len(events),
              "raw_bytes": len(raw), "packed_b64_bytes": len(packed)}
else:
    sample = json.loads(out_path.read_text(encoding="utf-8"))["inputs"]["event_sample"]
sample["ratio"] = sample["packed_b64_bytes"] / sample["raw_bytes"]

contract = capacity_contract()
rounds = 159  # life160 sizes are sampled at rounds 0 and 159
rate = {k: growth[k]["delta"] / rounds for k in ("core", "core.events", "records",
                                                  "evaluations", "rewrite_episodes")}
inputs = {
    "event_sample": sample,
    "core_default_bytes": contract["core_default_bytes"],
    "core_max_bytes": contract["core_max_bytes"],
    "runtime_core_multiplier": contract["runtime_core_multiplier"],
    "core_last_bytes_round_159": growth["core"]["last"],
    "runtime_state_bytes_round_159": life["sizes"]["159"]["state_bytes"],
    "rates_bytes_per_round": rate,
}
runtime_cap = contract["runtime_core_multiplier"] * contract["core_default_bytes"]
core_packed = (rate["core"] - rate["core.events"]) + rate["core.events"] * sample["ratio"]
unbounded = rate["records"] + rate["evaluations"]
draft = rate["records"] + rate["evaluations"] + rate["rewrite_episodes"]
results = {
    "core_rate_after_packing": core_packed,
    "round_core_hits_default_cap": rounds + (contract["core_default_bytes"] - growth["core"]["last"]) / core_packed,
    "round_core_hits_core_max": rounds + (contract["core_max_bytes"] - growth["core"]["last"]) / core_packed,
    "runtime_unbounded_history_rate": unbounded,
    "round_runtime_hits_cap": rounds + (runtime_cap - life["sizes"]["159"]["state_bytes"]) / (unbounded + 2 * core_packed),
    "draft_round_runtime_hits_cap_wrongly_including_episodes": rounds + (
        runtime_cap - life["sizes"]["159"]["state_bytes"]) / (draft + 2 * core_packed),
}
formulas = {
    "rate[x]": "(bytes of branch x at round 159 - at round 0) / 159, from life160_final.json",
    "ratio": "len(base64(zlib.compress(canonical_bytes(events)))) / len(canonical_bytes(events))",
    "core_rate_after_packing": "(rate[core] - rate[core.events]) + rate[core.events] * ratio",
    "round_core_hits_default_cap": "159 + (core_default_bytes - core_last) / core_rate_after_packing",
    "round_core_hits_core_max": "159 + (core_max_bytes - core_last) / core_rate_after_packing",
    "runtime_unbounded_history_rate": "rate[records] + rate[evaluations] (rewrite_episodes is bounded)",
    "round_runtime_hits_cap": "159 + (4*core_default_bytes - runtime_state_159) / "
                              "(runtime_unbounded_history_rate + 2*core_rate_after_packing)  "
                              "[2 = live core + persistent baseline]",
    "draft_...": "same with rate[rewrite_episodes] added (the draft's error, kept for audit)",
}
assumptions = [
    "EXTRAPOLATION, not measured: 160-round rates are assumed constant",
    "memory has not reached memory_capacity (its growth would stop there)",
    "event compression ratio comes from a 65-event character-course sample only",
    "events pack into the archive at event_capacity; the packed archive still counts toward core bytes",
]
out_path.write_text(json.dumps({"inputs": inputs, "formulas": formulas, "assumptions": assumptions,
                                "results": results}, indent=1), encoding="utf-8")
print(json.dumps(results, indent=1))
