#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-check recomputed facts against project self-reported receipts."""
import json
import os
import collections

OUT_DIR = r"D:\嵌合\work\verify"
RAW = os.path.join(OUT_DIR, "recompute_raw.json")

# Expected PASS semantics, derived from the protocol description (not from project code):
#  - ordinary fault run: exit_code == 0, output seqs complete 1..30, digests equal baseline
#  - delete_all: fail-closed, non-zero exit code, and NO_VALID_CHECKPOINT observed
DELETE_ALL_EXIT = 41  # project self-reports 41; we treat "non-zero" as the independent criterion

runs = json.load(open(RAW, "r", encoding="utf-8"))
by = {(r["suite"], r["seed"], r["run"]): r for r in runs}
baselines = {}
for (suite, seed, name), r in by.items():
    if name == "baseline":
        baselines[(suite, seed)] = r

problems = []
rows = []

def note(kind, path, msg):
    problems.append({"kind": kind, "path": path, "msg": msg})

for (suite, seed, name), r in sorted(by.items()):
    if r.get("missing_dir"):
        note("MISSING_DIR", r["dir"], "run directory does not exist")
        continue
    rec = r.get("receipt", {})
    po = r["output_sha256"]
    ps = r.get("final_state_sha256")
    bl = baselines.get((suite, seed), {})
    row = {
        "suite": suite, "seed": seed, "run": name,
        "status": rec.get("status"),
        "exit_code": r.get("run_meta", {}).get("exit_codes"),
        "out_sha": po[:12],
        "state_sha": (ps or "")[:12],
        "lines": r.get("output_lines"),
        "dup": r.get("seq_real_duplicates"),
        "missing": r.get("seq_missing"),
        "rejected": r.get("rejected_count_raw"),
        "rollback": r.get("rollback_count_raw"),
        "bad_slots": len(r.get("bad_slots", [])),
        "nvc": r.get("no_valid_checkpoint_present"),
    }
    rows.append(row)

    # --- 1. digest vs receipt ---
    if rec.get("final_output_sha256") != po:
        note("DIGEST_OUTPUT", r["dir"],
             "recomputed sha256(output.jsonl)=%s != receipt.final_output_sha256=%s" %
             (po, rec.get("final_output_sha256")))
    if rec.get("final_state_sha256") != ps:
        note("DIGEST_STATE", r["dir"],
             "recomputed sha256(final_state.json)=%s != receipt.final_state_sha256=%s" %
             (ps, rec.get("final_state_sha256")))
    if rec.get("baseline_output_sha256") != bl.get("output_sha256") and name != "baseline":
        note("BASELINE_REF", r["dir"],
             "receipt.baseline_output_sha256=%r != recomputed baseline %s" %
             (rec.get("baseline_output_sha256"), bl.get("output_sha256")))
    if rec.get("baseline_state_sha256") != bl.get("final_state_sha256") and name != "baseline":
        note("BASELINE_REF", r["dir"],
             "receipt.baseline_state_sha256=%r != recomputed baseline %s" %
             (rec.get("baseline_state_sha256"), bl.get("final_state_sha256")))
    if name != "baseline":
        # baseline_output_sha256 should equal the final digest too (recovery replays same stream)
        if rec.get("baseline_output_sha256") != po:
            note("RECOVERED_OUTPUT", r["dir"],
                 "final output digest %s differs from baseline digest %s" % (po, rec.get("baseline_output_sha256")))
        if rec.get("baseline_state_sha256") != ps:
            note("RECOVERED_STATE", r["dir"],
                 "final state digest %s differs from baseline digest %s" % (ps, rec.get("baseline_state_sha256")))

    # --- 2. duplicate / missing counters ---
    if rec.get("duplicate_output_count") != len(r.get("seq_real_duplicates", [])):
        note("DUP_COUNT", r["dir"],
             "receipt.duplicate_output_count=%s but recomputed=%s" %
             (rec.get("duplicate_output_count"), len(r.get("seq_real_duplicates", []))))
    if rec.get("missing_output_count") != len(r.get("seq_missing", [])):
        note("MISSING_COUNT", r["dir"],
             "receipt.missing_output_count=%s but recomputed=%s" %
             (rec.get("missing_output_count"), len(r.get("seq_missing", []))))
    # events counters
    if rec.get("rejected_checkpoint_count") != r.get("rejected_count_raw"):
        note("REJECT_COUNT", r["dir"],
             "receipt.rejected_checkpoint_count=%s but events show %s" %
             (rec.get("rejected_checkpoint_count"), r.get("rejected_count_raw")))
    if rec.get("rollback_count") != r.get("rollback_count_raw"):
        note("ROLLBACK_COUNT", r["dir"],
             "receipt.rollback_count=%s but events show %s" %
             (rec.get("rollback_count"), r.get("rollback_count_raw")))

    # --- 3. bad slots silently used ---
    if r.get("bad_slots"):
        note("BAD_SLOT_ON_DISK", r["dir"],
             "slots with issues: %s" % [(s["slot"], s["issues"]) for s in r["bad_slots"]])
    for s in r.get("bad_slots", []):
        rej_slots = [x["slot"] for x in r.get("rejected_slots", [])]
        if s["slot"] not in rej_slots:
            note("SILENT_BAD_SLOT", r["dir"] + "\\checkpoints\\" + s["slot"],
                 "slot %s has %s on disk but no CHECKPOINT_REJECTED names it" % (s["slot"], s["issues"]))

    # --- 4. exit code vs PASS semantics ---
    exits = r.get("run_meta", {}).get("exit_codes") or []
    if name == "delete_all":
        if not exits or exits[-1] == 0:
            note("DELETE_ALL_EXIT", r["dir"], "delete_all run did not fail closed, exit_codes=%s" % exits)
        if not r.get("no_valid_checkpoint_present"):
            note("DELETE_ALL_NVC", r["dir"], "delete_all run has no NO_VALID_CHECKPOINT event")
        if r.get("genesis_after_restart"):
            note("DELETE_ALL_GENESIS", r["dir"], "GENESIS appears after the restart START in delete_all")
    else:
        if not exits or exits[-1] != 0:
            note("EXIT_CODE", r["dir"], "non-delete_all run exit_codes=%s (expected final 0)" % exits)

    # --- 5. seq completeness ---
    if name != "delete_all":
        if r.get("seq_missing"):
            note("SEQ_MISSING", r["dir"], "missing seq: %s" % r.get("seq_missing"))
        if r.get("seq_real_duplicates"):
            note("SEQ_DUP", r["dir"], "duplicate seq: %s" % r.get("seq_real_duplicates"))
        if r.get("output_lines") != 30 and not r.get("seq_null"):
            note("LINE_COUNT", r["dir"], "output lines=%s (expected 30)" % r.get("output_lines"))
    else:
        if r.get("output_lines") != 12:
            note("DELETE_ALL_LINES", r["dir"], "delete_all output lines=%s (phase1 max_seq=12)" % r.get("output_lines"))

    # --- 6. verify_detail self-check booleans ---
    vd = r.get("verify_detail", {})
    chk = vd.get("checks", {})
    for key in ("output_digest_matches", "state_digest_matches", "event_seq_complete",
                "no_duplicate_output", "no_missing_output", "organism_id_unchanged",
                "exit_code_is_0", "exit_code_is_41", "no_new_output",
                "no_fabricated_state", "no_valid_checkpoint_logged"):
        if key in chk and chk[key] is not True:
            note("VD_CHECK", r["dir"], "verify_detail.checks.%s is %r" % (key, chk[key]))

# --- global counters from manifest receipt ---
man = json.load(open(r"D:\嵌合\manifests\b0_receipt.json", "r", encoding="utf-8"))
counts = collections.Counter()
pass_counts = collections.Counter()
for (suite, seed, name), r in by.items():
    if name == "baseline":
        continue
    counts[(suite, seed)] += 1
    if r.get("receipt", {}).get("status") == "PASS":
        pass_counts[(suite, seed)] += 1

summary = {
    "manifest_b0": man,
    "run_counts": {"%s/seed%d" % k: v for k, v in sorted(counts.items())},
    "pass_counts": {"%s/seed%d" % k: v for k, v in sorted(pass_counts.items())},
    "total_runs_excl_baseline": sum(counts.values()),
    "total_pass_excl_baseline": sum(pass_counts.values()),
    "total_dirs": len(runs),
    "problems": problems,
    "problem_kinds": dict(collections.Counter(p["kind"] for p in problems)),
}
with open(os.path.join(OUT_DIR, "crosscheck.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)

print(json.dumps({k: summary[k] for k in ("run_counts", "pass_counts",
                                          "total_runs_excl_baseline", "total_pass_excl_baseline",
                                          "total_dirs", "problem_kinds")}, ensure_ascii=False, indent=1))
print("--- problems ---")
for p in problems:
    print(p["kind"], "|", p["path"], "|", p["msg"])
