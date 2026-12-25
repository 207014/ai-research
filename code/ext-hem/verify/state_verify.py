#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Deep independent verification of CNO-B0 raw artefacts.

Checks that go beyond digest comparison:
  A. Replay the task stream (input.jsonl) and verify final_state.json fields.
  B. Verify every on-disk slot payload reproduces the state of its declared event_seq.
  C. Verify restart arithmetic in b0b kill runs (RESTORED + REPLAY -> next commit).
  D. Verify b0d fault mapping: fault.slot <=> rejected slot, ROLLBACK generation order.
  E. Cross-run determinism: same (seed, event_seq) must yield identical payload bytes.

Standard library only; no cno_runtime import.
"""
import hashlib
import json
import os
import collections

RUNS_ROOT = os.environ.get("B0_RUNS_ROOT") or r"D:\嵌合\work\runs"
OUT_DIR = r"D:\嵌合\work\verify"
WINDOW = 8


def read_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(p):
    out = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def sha_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def expected_state(inputs, upto):
    """Recompute the protocol state after processing seq 1..upto, from inputs only."""
    vals = [None] * (upto + 1)
    task = [None] * (upto + 1)
    run = 0
    obs = []
    last = None
    for row in inputs:
        s = row.get("seq")
        if not isinstance(s, int) or s > upto:
            continue
        v = row.get("value")
        run += v
        obs.append(v)
        obs = obs[-WINDOW:]
        last = v
        vals[s] = run
        task[s] = row.get("task_id")
    return {"counter": upto, "event_seq": upto, "running_sum": run,
            "observations": obs, "last_value": last, "last_task_id": task[upto]}


def check_state_block(blk, exp, label, issues):
    if blk is None:
        issues.append(label + ": missing")
        return
    mem = blk.get("memory") or {}
    if blk.get("counter") != exp["counter"]:
        issues.append("%s: counter=%s expected=%s" % (label, blk.get("counter"), exp["counter"]))
    if blk.get("event_seq") != exp["event_seq"]:
        issues.append("%s: event_seq=%s expected=%s" % (label, blk.get("event_seq"), exp["event_seq"]))
    if mem.get("running_sum") != exp["running_sum"]:
        issues.append("%s: running_sum=%s expected=%s" % (label, mem.get("running_sum"), exp["running_sum"]))
    if mem.get("observations") != exp["observations"]:
        issues.append("%s: observations=%s expected=%s" % (label, mem.get("observations"), exp["observations"]))
    if mem.get("last_value") != exp["last_value"]:
        issues.append("%s: last_value=%s expected=%s" % (label, mem.get("last_value"), exp["last_value"]))
    if blk.get("last_task_id") != exp["last_task_id"]:
        issues.append("%s: last_task_id=%s expected=%s" % (label, blk.get("last_task_id"), exp["last_task_id"]))
    if blk.get("schema") != 1:
        issues.append("%s: schema=%s expected 1" % (label, blk.get("schema")))


def enumerate_dirs():
    out = []
    for suite in ("b0b", "b0d"):
        for seed in (0, 1, 2):
            base = os.path.join(RUNS_ROOT, suite, "seed%d" % seed)
            if not os.path.isdir(base):
                continue
            names = ["baseline"] + sorted(n for n in os.listdir(base)
                                          if n != "baseline" and os.path.isdir(os.path.join(base, n)))
            for name in names:
                out.append((suite, seed, name, os.path.join(base, name)))
    return out


def main():
    results = []
    payload_index = collections.defaultdict(set)  # (seed, event_seq) -> {(sha, slot)}
    for suite, seed, name, d in enumerate_dirs():
        if not os.path.isdir(d):
            continue
        rec = {"suite": suite, "seed": seed, "run": name, "issues": []}
        ip = os.path.join(d, "input.jsonl")
        inputs = read_jsonl(ip)
        rec["input_rows"] = len(inputs)
        rec["input_seqs"] = sorted(set(r.get("seq") for r in inputs))

        # ---- A. final state ----
        fsp = os.path.join(d, "final_state.json")
        fs = read_json(fsp)
        upto = fs.get("event_seq")
        if isinstance(upto, int):
            exp = expected_state(inputs, upto)
            check_state_block(fs, exp, "final_state", rec["issues"])
        rec["final_state_event_seq"] = upto
        rec["final_state_counter"] = fs.get("counter")
        rec["final_state_history_digest"] = fs.get("history_digest")
        rec["final_state_organism_id"] = fs.get("organism_id")

        # ---- B. slots ----
        cp = os.path.join(d, "checkpoints")
        rec["slots"] = []
        if os.path.isdir(cp):
            for sname in sorted(os.listdir(cp)):
                sd = os.path.join(cp, sname)
                mp = os.path.join(sd, "meta.json")
                pp = os.path.join(sd, "payload.json")
                if not (os.path.isfile(mp) and os.path.isfile(pp)):
                    rec["issues"].append("%s: missing meta or payload" % sname)
                    continue
                meta = read_json(mp)
                pl = read_json(pp)
                eseq = meta.get("event_seq")
                exp = expected_state(inputs, eseq) if isinstance(eseq, int) else None
                if exp is not None:
                    check_state_block(pl, exp, "%s.payload(eseq=%d)" % (sname, eseq), rec["issues"])
                if meta.get("organism_id") != pl.get("organism_id"):
                    rec["issues"].append("%s: organism_id meta=%s payload=%s" %
                                         (sname, meta.get("organism_id"), pl.get("organism_id")))
                rec["slots"].append({"slot": sname, "event_seq": eseq,
                                     "generation": meta.get("generation"),
                                     "payload_sha256": sha_file(pp),
                                     "payload_bytes": os.path.getsize(pp),
                                     "meta_payload_bytes": meta.get("payload_bytes"),
                                     "previous_sha256": meta.get("previous_sha256")})
                payload_index[(seed, eseq)].add((sha_file(pp), sname, suite))

        # max committed generation actually reachable on disk
        gens = [s["generation"] for s in rec["slots"] if isinstance(s["generation"], int)]
        rec["max_slot_generation"] = max(gens) if gens else None

        # ---- C. event arithmetic ----
        ev = read_jsonl(os.path.join(d, "organism_events.jsonl"))
        rec["event_count"] = len(ev)
        types = [e.get("type") for e in ev]
        rec["event_types"] = types
        starts = [i for i, t in enumerate(types) if t == "START"]
        rec["starts"] = len(starts)
        rec["genesis_after_first_start"] = [
            i for i, t in enumerate(types) if t == "GENESIS" and i > starts[0]] if starts else []
        rec["genesis_after_restart"] = [
            i for i, t in enumerate(types) if t == "GENESIS" and len(starts) > 1 and i > starts[1]]
        restored = [e for e in ev if e.get("type") == "RESTORED"]
        replays = [e for e in ev if e.get("type") == "REPLAY"]
        rec["restored"] = [{"event_seq": e.get("event_seq"), "generation": e.get("generation"),
                            "slot": e.get("slot")} for e in restored]
        rec["replays"] = [{"event_seq": e.get("event_seq"), "events": e.get("events")} for e in replays]
        rec["stops"] = len([t for t in types if t == "STOP"])
        rec["errors"] = len([t for t in types if t == "ERROR"])
        if len(starts) > 1 and restored and replays:
            rest_idx = min(i for i, e in enumerate(ev) if e.get("type") == "RESTORED")
            first_commit_after = None
            for e in ev[rest_idx + 1:]:
                if e.get("type") == "CHECKPOINT_COMMITTED":
                    first_commit_after = e.get("event_seq")
                    break
            # restored R + replayed k events -> state at R+k; the next checkpoint may either
            # re-commit R+k (replay is checkpointed) or wait for the next new event R+k+1.
            R = restored[0].get("event_seq")
            k = replays[0].get("events")
            rec["restart_arithmetic"] = {
                "restored_event_seq": R,
                "replay_events": k,
                "first_commit_after": first_commit_after,
                "recommit_replay_expected": R + k,
                "skip_replay_expected": R + k + 1,
                "matches_recommit": first_commit_after == R + k,
                "matches_skip": first_commit_after == R + k + 1,
            }
            if not (rec["restart_arithmetic"]["matches_recommit"]
                    or rec["restart_arithmetic"]["matches_skip"]):
                rec["issues"].append("restart arithmetic inconsistent: %s" % rec["restart_arithmetic"])

        # ---- generation / event_seq relation, taken from the event log itself ----
        commits = [e for e in ev if e.get("type") == "CHECKPOINT_COMMITTED"]
        deltas = sorted(set(e.get("generation") - e.get("event_seq") for e in commits
                            if isinstance(e.get("generation"), int) and isinstance(e.get("event_seq"), int)))
        rec["gen_minus_eseq"] = deltas
        # disk meta must equal the LAST commit event for that slot
        last_commit = {}
        for e in commits:
            last_commit[e.get("slot")] = e
        for s in rec["slots"]:
            e = last_commit.get(s["slot"])
            if e is None:
                rec["issues"].append("%s: on-disk slot has no matching commit event" % s["slot"])
            else:
                if e.get("generation") != s["generation"]:
                    rec["issues"].append("%s: meta.generation=%s != last commit generation=%s" %
                                         (s["slot"], s["generation"], e.get("generation")))
                if e.get("event_seq") != s["event_seq"]:
                    rec["issues"].append("%s: meta.event_seq=%s != last commit event_seq=%s" %
                                         (s["slot"], s["event_seq"], e.get("event_seq")))
        # ---- previous_sha256 chain, verifiable only when the predecessor payload is on disk ----
        by_eseq = {s["event_seq"]: s for s in rec["slots"] if isinstance(s["event_seq"], int)}
        links_ok, links_unverifiable = 0, 0
        for s in rec["slots"]:
            pred = by_eseq.get(s["event_seq"] - 1) if isinstance(s["event_seq"], int) else None
            if pred is None:
                links_unverifiable += 1
                continue
            if s.get("previous_sha256") == pred["payload_sha256"]:
                links_ok += 1
            else:
                rec["issues"].append("%s: previous_sha256 != payload sha of event_seq %s" %
                                     (s["slot"], s["event_seq"] - 1))
        rec["chain_links_verified"] = links_ok
        rec["chain_links_unverifiable"] = links_unverifiable

        # ---- D. b0d fault mapping ----
        if suite == "b0d" and name != "baseline":
            meta = read_json(os.path.join(d, "run_meta.json"))
            fault = meta.get("fault") or {}
            rec["fault"] = fault
            rej = [e for e in ev if e.get("type") == "CHECKPOINT_REJECTED"]
            rb = [e for e in ev if e.get("type") == "ROLLBACK"]
            rec["rejected"] = [{"slot": e.get("slot"), "reason": e.get("reason")} for e in rej]
            rec["rollbacks"] = [{"from": e.get("from_generation"), "to": e.get("to_generation"),
                                 "slot": e.get("slot")} for e in rb]
            if name == "delete_all":
                if not any(t == "NO_VALID_CHECKPOINT" for t in types):
                    rec["issues"].append("delete_all: no NO_VALID_CHECKPOINT event")
                if rec["stops"] != 1:
                    rec["issues"].append("delete_all: stop count=%d expected 1" % rec["stops"])
                if rec["errors"] == 0:
                    rec["issues"].append("delete_all: no ERROR event")
            else:
                if fault.get("slot") and rej and rej[0].get("slot") != fault.get("slot"):
                    rec["issues"].append("fault slot %s != rejected slot %s" %
                                         (fault.get("slot"), rej[0].get("slot")))
                if not rej:
                    rec["issues"].append("b0d fault run produced no CHECKPOINT_REJECTED")
                if rb:
                    if rb[0].get("from_generation") <= rb[0].get("to_generation"):
                        rec["issues"].append("ROLLBACK from<=to: %s" % rb[0])
                    if fault.get("generation") is not None and rb[0].get("from_generation") != fault.get("generation"):
                        rec["issues"].append("ROLLBACK from_generation=%s != fault.generation=%s" %
                                             (rb[0].get("from_generation"), fault.get("generation")))
        results.append(rec)

    # ---- E. cross-run determinism of payloads ----
    nondet = []
    for key, s in sorted(payload_index.items()):
        shas = set(x[0] for x in s)
        if len(shas) > 1:
            nondet.append({"seed": key[0], "event_seq": key[1],
                           "variants": sorted([list(x) for x in s])})

    allissues = [{"run": "%s/seed%d/%s" % (r["suite"], r["seed"], r["run"]),
                  "dir": os.path.join(RUNS_ROOT, r["suite"], "seed%d" % r["seed"], r["run"]),
                  "issues": r["issues"]} for r in results if r["issues"]]

    summary = {
        "runs_checked": len(results),
        "runs_with_issues": len(allissues),
        "issues": allissues,
        "payload_determinism_violations": nondet,
        "payload_points_compared": len(payload_index),
        "gen_minus_eseq": {"%s/seed%d/%s" % (r["suite"], r["seed"], r["run"]): r.get("gen_minus_eseq")
                           for r in results},
        "restart_arithmetic": {"%s/seed%d/%s" % (r["suite"], r["seed"], r["run"]): r.get("restart_arithmetic")
                               for r in results if "restart_arithmetic" in r},
        "chain_links": {"%s/seed%d/%s" % (r["suite"], r["seed"], r["run"]):
                        [r.get("chain_links_verified"), r.get("chain_links_unverifiable")]
                        for r in results},
        "event_counts": {"%s/seed%d/%s" % (r["suite"], r["seed"], r["run"]):
                         {"events": r.get("event_count"), "starts": r.get("starts"),
                          "stops": r.get("stops"), "errors": r.get("errors")}
                         for r in results},
    }
    with open(os.path.join(OUT_DIR, "state_verify.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: summary[k] for k in ("runs_checked", "runs_with_issues",
                                              "payload_points_compared",
                                              "payload_determinism_violations")},
                     ensure_ascii=False, indent=1))
    for it in allissues:
        print("ISSUE", it["run"])
        for m in it["issues"]:
            print("   ", m)


if __name__ == "__main__":
    main()
