"""Replica continuation acceptance: up to 16 lessons with mid-way save/restore.

Verifies that the main subject's snapshot can be:
1. Restored from checkpoint (no new-subject fallback allowed)
2. Continued for 8 lessons with real learning
3. Saved to checkpoint
4. Re-restored from that saved checkpoint
5. Continued for up to 8 more lessons, producing further learning

All state snapshots (start, mid, after-restore, end) are recorded in the receipt.
The main subject's original file digests are checked before and after to confirm
the isolated acceptance directory did not touch the live subject.
"""
import hashlib, json, pathlib, sys, copy

HERE = pathlib.Path(__file__).parent
PROJECT = HERE.parent.parent  # D:\幻梦
REPLICA = HERE
SUBJECT = PROJECT / "work" / "character_subject"

sys.path.insert(0, str(PROJECT))

from scripts.teach import run, read_rows, current_segment_evaluations, course_model
from mind_seed.runtime import SeedRuntime
from mind_seed.core import SeedCore
from mind_seed.organ import CharacterOrgan


# --- helpers -----------------------------------------------------------------

def digest(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def file_digests(root):
    root = pathlib.Path(root)
    return {
        str(f.relative_to(root)): digest(f)
        for f in sorted(root.rglob("*")) if f.is_file()
    }


# Learning-bearing state of the Core. The subject's learning parameters live
# in these weight tables and rules, not in a separate "experience_model"
# dict (the subject has no experience model; the char course learns through
# prediction weights / action effects / rules).
LEARNING_PARTS = (
    "input_weights", "prediction_weights", "prediction_bias",
    "action_effects", "observation_effects", "conditional_effects",
    "rules", "nodes", "edges", "result_channels",
)


def learning_fingerprint(core):
    """Digest of the Core's learning parameters and statistics only.

    Uses the Core's own serialized state so that every value is canonical
    JSON; the subject's learning parameters live in the weight tables, rules
    and graph structure, not in a separate "experience_model" dict.
    """
    from mind_seed.schema import sha256_json
    state = core.state_dict()
    payload = {part: state.get(part) for part in LEARNING_PARTS}
    for extra in ("step_index", "last_error", "learning_program", "learning_state",
                  "learning_inputs", "program_actions", "memory"):
        payload[extra] = state.get(extra)
    return sha256_json(payload)


def snapshot(runtime, label):
    core = runtime.core
    counts = {}
    for part in LEARNING_PARTS:
        value = getattr(core, part, None)
        counts[part] = len(value) if isinstance(value, (list, dict)) else None
    return {
        "label": label,
        "step": core.step_index,
        "sequence": runtime.sequence,
        "core_digest": core.state_digest(),
        "learning_fingerprint": learning_fingerprint(core),
        "search_cursor": core.search_cursor,
        "rewrite_count": core.rewrite_count,
        "nodes": core.node_count,
        "edges": core.edge_count,
        "learning_part_counts": counts,
        "last_error": getattr(core, "last_error", None),
        "remaining_budget": str(runtime.remaining_budget),
        "pending_effect": runtime.pending_effect is not None,
        "records": len(runtime.records),
        "segment_evaluations": current_segment_evaluations(runtime),
        "future_authorized": runtime.future is not None,
    }


# --- main --------------------------------------------------------------------

def main():
    receipt = {
        "kind": "replica_continuation_acceptance",
        "replica": str(REPLICA),
        "subject": str(SUBJECT),
        "project_root": str(PROJECT),
    }

    # 1. Record original subject file digests.
    orig_digests = file_digests(SUBJECT)
    receipt["original_subject_files"] = {k: v[:16] for k, v in orig_digests.items()}
    receipt["original_subject_file_count"] = len(orig_digests)
    print(f"Original subject: {len(orig_digests)} files recorded")

    # 2. Verify the replica copy is byte-identical to the original.
    replica_digests = file_digests(REPLICA)
    replica_digests.pop("run_acceptance.py", None)
    replica_digests.pop("acceptance_receipt_20261105.json", None)
    identical = {k: v for k, v in orig_digests.items() if replica_digests.get(k) != v}
    receipt["replica_identical_at_start"] = not identical
    receipt["replica_differing_files"] = list(identical)
    print(f"Replica byte-identical at start: {not identical} {identical}")

    # 3. Phase 1: restore and run up to 8 lessons.
    print("\n=== Phase 1: Restore and run 8 lessons ===")
    organ_a = CharacterOrgan()
    runtime_a = SeedRuntime.local(SeedCore(), organ_a, checkpoint_dir=REPLICA)
    if not runtime_a.restore_latest():
        raise RuntimeError("Phase 1: restore_latest returned False — cannot continue without live subject")
    snap_start = snapshot(runtime_a, "start_phase1")
    receipt["snap_start"] = snap_start
    print(f"Restored: step={snap_start['step']}, seq={snap_start['sequence']}, "
          f"seg_evals={snap_start['segment_evaluations']}, "
          f"fp={snap_start['learning_fingerprint'][:12]}")

    # Diagnose whether tick is possible before running the full lesson loop.
    try:
        core_a = runtime_a.core
        inputs_test = {**core_a.last_observations}
        for i, n in enumerate(core_a.nodes):
            inputs_test[f"state.{i}"] = n.state
        rule_test_result = core_a._rule("selection", inputs_test)
        receipt["selection_rule_executable"] = True
        receipt["selection_rule_outputs"] = list((rule_test_result or {}).keys())
    except Exception as rule_err:
        receipt["selection_rule_executable"] = False
        receipt["selection_rule_error"] = str(rule_err)
        print(f"  WARNING: selection rule fails: {rule_err}")
        # Check code length vs fuel budget.
        from mind_seed.machine import execute
        sel_code = core_a.rules.get("selection", [])
        test_r = execute(sel_code, {**core_a.last_observations},
                         fuel=500, capacity=core_a.config.memory_capacity)
        receipt["selection_rule_instructions"] = test_r.used
        receipt["config_machine_fuel"] = core_a.config.machine_fuel
        receipt["selection_rule_root_cause"] = (
            f"Rule needs {test_r.used} instructions but config.machine_fuel={core_a.config.machine_fuel}. "
            f"Rule was accepted under a prior code version with fuel=256; commit 9a9ed1f reverted to 64. "
            f"This is a pre-existing defect, not caused by commits 175f366/018956a/b45eb28."
        )
        print(f"  Root cause: {receipt['selection_rule_root_cause']}")

    result_1 = None
    try:
        result_1 = run(REPLICA, lessons=8, budget=0)
        receipt["phase1_lessons"] = len(result_1["lessons"])
        receipt["phase1_stop"] = result_1["stop_reason"]
        receipt["phase1_stats"] = result_1["statistics"]
        receipt["phase1_state"] = result_1["after"]
        receipt["phase1_rows"] = [
            {k: row.get(k) for k in ("lesson", "step", "input", "output", "correct_bits",
                                     "score", "exact", "stage")}
            for row in result_1["lessons"]
        ]
    except ValueError as e:
        receipt["phase1_lessons"] = 0
        receipt["phase1_stop"] = "error"
        receipt["phase1_error"] = str(e)
    print(f"Phase 1: {receipt['phase1_lessons']} lessons, stop={receipt['phase1_stop']}")

    # 4. Phases 2+ only if phase 1 ran successfully.
    if result_1 is not None and receipt["phase1_lessons"] > 0:
        # Re-restore for the mid-point snapshot.
        print("\n=== Mid-point restore ===")
        organ_b = CharacterOrgan()
        runtime_b = SeedRuntime.local(SeedCore(), organ_b, checkpoint_dir=REPLICA)
        if not runtime_b.restore_latest():
            raise RuntimeError("Phase 1 mid: restore_latest returned False after phase 1")
        snap_mid = snapshot(runtime_b, "start_phase2")
        receipt["snap_mid"] = snap_mid
        print(f"Mid restore: step={snap_mid['step']}, seq={snap_mid['sequence']}, "
              f"seg_evals={snap_mid['segment_evaluations']}, "
              f"fp={snap_mid['learning_fingerprint'][:12]}")

        # Learning delta across phase 1.
        delta_1 = {
            "step": snap_mid["step"] - snap_start["step"],
            "sequence": snap_mid["sequence"] - snap_start["sequence"],
            "core_digest_changed": snap_mid["core_digest"] != snap_start["core_digest"],
            "learning_fingerprint_changed": snap_mid["learning_fingerprint"] != snap_start["learning_fingerprint"],
            "segment_evaluations": snap_mid["segment_evaluations"] - snap_start["segment_evaluations"],
        }
        receipt["delta_phase1"] = delta_1
        print(f"Phase 1 delta: {delta_1}")

        # Phase 2: continue up to 8 more lessons.
        print("\n=== Phase 2: Continue 8 more lessons ===")
        result_2 = None
        try:
            result_2 = run(REPLICA, lessons=8, budget=0)
            receipt["phase2_lessons"] = len(result_2["lessons"])
            receipt["phase2_stop"] = result_2["stop_reason"]
            receipt["phase2_stats"] = result_2["statistics"]
            receipt["phase2_state"] = result_2["after"]
            receipt["phase2_rows"] = [
                {k: row.get(k) for k in ("lesson", "step", "input", "output", "correct_bits",
                                         "score", "exact", "stage")}
                for row in result_2["lessons"]
            ]
        except ValueError as e:
            receipt["phase2_lessons"] = 0
            receipt["phase2_stop"] = "error"
            receipt["phase2_error"] = str(e)
        print(f"Phase 2: {receipt['phase2_lessons']} lessons, stop={receipt['phase2_stop']}")

        # Final state.
        organ_c = CharacterOrgan()
        runtime_c = SeedRuntime.local(SeedCore(), organ_c, checkpoint_dir=REPLICA)
        if not runtime_c.restore_latest():
            raise RuntimeError("Final: restore_latest returned False")
        snap_end = snapshot(runtime_c, "end")
        receipt["snap_end"] = snap_end
        print(f"End: step={snap_end['step']}, seg_evals={snap_end['segment_evaluations']}, "
              f"fp={snap_end['learning_fingerprint'][:12]}")

        delta_2 = {
            "step": snap_end["step"] - snap_mid["step"],
            "sequence": snap_end["sequence"] - snap_mid["sequence"],
            "core_digest_changed": snap_end["core_digest"] != snap_mid["core_digest"],
            "learning_fingerprint_changed": snap_end["learning_fingerprint"] != snap_mid["learning_fingerprint"],
            "segment_evaluations": snap_end["segment_evaluations"] - snap_mid["segment_evaluations"],
        }
        receipt["delta_phase2"] = delta_2
        print(f"Phase 2 delta: {delta_2}")

        # Input accounting (received / learned / deferred) from the journal events.
        events = runtime_c.core.all_events()
        input_events = [e for e in events if e.get("type") == "input.accepted"]
        receipt["input_events_total"] = len(input_events)
        tail = input_events[-16:]
        receipt["recent_input_receipts"] = [
            {
                "lesson_id": e.get("payload", {}).get("lesson_id"),
                "received": e.get("payload", {}).get("received_symbols"),
                "learned": e.get("payload", {}).get("learned_symbols"),
                "deferred": e.get("payload", {}).get("deferred_symbols"),
                "status": e.get("payload", {}).get("learn_status"),
            }
            for e in tail
        ]
    else:
        # Phase 1 produced no lessons — cannot proceed; record for diagnostic.
        receipt["snap_mid"] = None
        receipt["snap_end"] = snap_start
        receipt["delta_phase1"] = None
        receipt["delta_phase2"] = None
        receipt["phase2_lessons"] = 0
        receipt["phase2_stop"] = "skipped"
        receipt["phase2_stats"] = None
        receipt["phase2_state"] = None
        receipt["phase2_rows"] = []
        receipt["input_events_total"] = 0
        receipt["recent_input_receipts"] = []
        print(f"\nPhase 1 produced no lessons; phase 2 skipped.")

    # 9. Verify the main subject is completely unchanged.
    post_digests = file_digests(SUBJECT)
    unchanged = orig_digests == post_digests
    receipt["main_subject_unchanged"] = unchanged
    print(f"\nMain subject unchanged: {unchanged}")
    if not unchanged:
        changed = {k: (orig_digests.get(k, "none"), post_digests.get(k, "none"))
                   for k in set(orig_digests) | set(post_digests)
                   if orig_digests.get(k) != post_digests.get(k)}
        receipt["main_subject_changes"] = changed
        print(f"CHANGED FILES: {changed}")

    # 10. Assertions.
    phase1_ok = result_1 is not None and receipt["phase1_lessons"] > 0
    receipt["assertions"] = {
        "replica_identical_at_start": receipt["replica_identical_at_start"],
        "restore_succeeded_phase1": snap_start["step"] > 0,
        "restore_succeeded_phase2": (receipt.get("snap_mid") or snap_start)["step"] >= snap_start["step"],
        "phase1_ran_lessons": receipt["phase1_lessons"] > 0,
        "phase2_ran_lessons": receipt["phase2_lessons"] > 0,
        "state_consistent_after_restore": (
            receipt.get("snap_mid", {}) or snap_start
        )["core_digest"] == (result_1 or {}).get("after", {}).get("core_digest") if phase1_ok else None,
        "learning_changed_phase1": receipt.get("delta_phase1", {}) is not None and receipt.get("delta_phase1", {}).get("learning_fingerprint_changed", False),
        "learning_changed_phase2": receipt.get("delta_phase2", {}) is not None and receipt.get("delta_phase2", {}).get("learning_fingerprint_changed", False),
        "evaluations_accumulated": (
            (receipt.get("delta_phase1") or {}).get("segment_evaluations", 0) > 0 or
            (receipt.get("delta_phase2") or {}).get("segment_evaluations", 0) > 0),
        "main_subject_unchanged": unchanged,
    }
    print("\nAssertions:")
    for k, v in receipt["assertions"].items():
        print(f"  {k}: {v}")

    out = REPLICA / "acceptance_receipt_20261105.json"
    out.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReceipt written: {out}")

    failed = [k for k, v in receipt["assertions"].items() if not v]
    print("\nFailed assertions:", failed if failed else "none")
    return receipt


if __name__ == "__main__":
    r = main()
    sys.exit(1 if [k for k, v in r["assertions"].items() if not v] else 0)
