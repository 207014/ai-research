#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Independent re-computation of CNO-B0 experiment results from raw files.

Constraints honoured here:
  * Python standard library only.
  * No import of cno_runtime.runner / checkpoint / protocol (see SELF_CHECK below).
  * Nothing outside D:\\嵌合\\work\\verify is written.

SELF_CHECK: this file contains no reference to the project runtime package.
"""
import hashlib
import json
import os
import sys
import collections

RUNS_ROOT = os.environ.get("B0_RUNS_ROOT") or r"D:\嵌合\work\runs"
OUT_DIR = r"D:\嵌合\work\verify"
FULL_SEQ = set(range(1, 31))  # protocol expects seq 1..30


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    with open(path, "rb") as f:
        return sha256_bytes(f.read())


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    rows = []
    bad = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:  # noqa: BLE001
                bad.append({"line": lineno, "error": str(exc)})
    return rows, bad


def enumerate_runs():
    """Discover run directories from disk (no hardcoded repeat index)."""
    runs = []
    for suite in ("b0b", "b0d"):
        for seed in (0, 1, 2):
            base = os.path.join(RUNS_ROOT, suite, "seed%d" % seed)
            if not os.path.isdir(base):
                continue
            names = ["baseline"] + sorted(n for n in os.listdir(base)
                                          if n != "baseline" and os.path.isdir(os.path.join(base, n)))
            for name in names:
                runs.append((suite, seed, name, os.path.join(base, name)))
    return runs


def scan_slots(run_dir):
    """Independent slot validation from disk only."""
    cp = os.path.join(run_dir, "checkpoints")
    slots = []
    if not os.path.isdir(cp):
        return slots
    for name in sorted(os.listdir(cp)):
        sdir = os.path.join(cp, name)
        if not os.path.isdir(sdir):
            continue
        mp = os.path.join(sdir, "meta.json")
        pp = os.path.join(sdir, "payload.json")
        entry = {"slot": name, "has_meta": os.path.isfile(mp),
                 "has_payload": os.path.isfile(pp), "issues": [], "meta": None}
        if not entry["has_meta"] or not entry["has_payload"]:
            entry["issues"].append("missing_file")
            slots.append(entry)
            continue
        try:
            meta = read_json(mp)
            entry["meta"] = meta
        except Exception as exc:  # noqa: BLE001
            entry["issues"].append("meta_unparsable:%s" % exc)
            slots.append(entry)
            continue
        pb = read_bytes(pp)
        entry["payload_len"] = len(pb)
        entry["payload_sha256"] = sha256_bytes(pb)
        entry["meta_payload_bytes"] = meta.get("payload_bytes")
        entry["meta_payload_sha256"] = meta.get("payload_sha256")
        entry["meta_schema"] = meta.get("schema")
        entry["meta_organism_id"] = meta.get("organism_id")
        entry["meta_generation"] = meta.get("generation")
        entry["meta_event_seq"] = meta.get("event_seq")
        entry["meta_committed"] = meta.get("committed")
        if meta.get("payload_bytes") != len(pb):
            entry["issues"].append("payload_bytes_mismatch")
        if meta.get("payload_sha256") != entry["payload_sha256"]:
            entry["issues"].append("payload_sha256_mismatch")
        if meta.get("schema") != 1:
            entry["issues"].append("schema_not_1")
        if not meta.get("committed"):
            entry["issues"].append("committed_false")
        # payload internal self-consistency: is payload valid json at all?
        try:
            pj = json.loads(pb.decode("utf-8"))
            entry["payload_json_ok"] = True
            entry["payload_keys"] = sorted(pj.keys()) if isinstance(pj, dict) else None
            if isinstance(pj, dict) and pj.get("organism_id") is not None:
                entry["payload_organism_id"] = pj.get("organism_id")
                if meta.get("organism_id") != pj.get("organism_id"):
                    entry["issues"].append("organism_id_meta_vs_payload")
        except Exception as exc:  # noqa: BLE001
            entry["payload_json_ok"] = False
            entry["issues"].append("payload_unparsable:%s" % exc)
        slots.append(entry)
    return slots


def parse_events(path):
    rows, bad = read_jsonl(path)
    return rows, bad


def analyse(run_dir, suite, seed, name):
    rec = {"suite": suite, "seed": seed, "run": name, "dir": run_dir, "files": {}}
    op = os.path.join(run_dir, "output.jsonl")
    sp = os.path.join(run_dir, "final_state.json")
    ip = os.path.join(run_dir, "input.jsonl")
    ep = os.path.join(run_dir, "organism_events.jsonl")
    rcp = os.path.join(run_dir, "receipt.json")
    rmp = os.path.join(run_dir, "run_meta.json")
    vdp = os.path.join(run_dir, "verify_detail.json")

    rec["files"]["output_exists"] = os.path.isfile(op)
    rec["files"]["final_state_exists"] = os.path.isfile(sp)
    rec["files"]["events_exists"] = os.path.isfile(ep)
    rec["files"]["receipt_exists"] = os.path.isfile(rcp)
    rec["files"]["run_meta_exists"] = os.path.isfile(rmp)

    # ---- output.jsonl ----
    if rec["files"]["output_exists"]:
        out_bytes = read_bytes(op)
        rec["output_sha256"] = sha256_bytes(out_bytes)
        rows, bad = read_jsonl(op)
        rec["output_lines"] = len(rows)
        rec["output_parse_errors"] = bad
        seqs = [r.get("seq") for r in rows]
        rec["output_seq_null"] = sum(1 for s in seqs if s is None)
        known = set(s for s in seqs if isinstance(s, int))
        rec["seq_count"] = len(seqs)
        rec["seq_unique_count"] = len(known)
        dup = [k for k, v in collections.Counter(known).items() if v > 1]
        rec["seq_duplicates"] = sorted(dup)
        counted = [s for s in seqs if isinstance(s, int)]
        cnt = collections.Counter(counted)
        rec["seq_real_duplicates"] = sorted([k for k, v in cnt.items() if v > 1])
        rec["seq_missing"] = sorted(FULL_SEQ - known)
        rec["seq_extra"] = sorted(known - FULL_SEQ)
        rec["output_lines_first12_sha256"] = sha256_bytes(b"".join(
            open(op, "rb").readlines()[:12])) if len(open(op, "rb").readlines()) >= 12 else None
    # ---- final_state.json ----
    if rec["files"]["final_state_exists"]:
        rec["final_state_sha256"] = sha256_file(sp)
        try:
            fs = read_json(sp)
            rec["final_state"] = fs
            rec["final_state_organism_id"] = fs.get("organism_id")
            rec["final_state_counter"] = fs.get("counter")
            rec["final_state_event_seq"] = fs.get("event_seq")
            rec["final_state_generation"] = fs.get("generation")
        except Exception as exc:  # noqa: BLE001
            rec["final_state_parse_error"] = str(exc)

    # ---- receipts ----
    if rec["files"]["receipt_exists"]:
        rec["receipt"] = read_json(rcp)
    if rec["files"]["run_meta_exists"]:
        rec["run_meta"] = read_json(rmp)
    if os.path.isfile(vdp):
        try:
            rec["verify_detail"] = read_json(vdp)
        except Exception as exc:  # noqa: BLE001
            rec["verify_detail_parse_error"] = str(exc)

    # ---- organism events ----
    if rec["files"]["events_exists"]:
        ev, evbad = parse_events(ep)
        rec["event_count"] = len(ev)
        rec["event_parse_errors"] = evbad
        types = collections.Counter(e.get("type") for e in ev)
        rec["event_types"] = dict(types)
        rejected = [e for e in ev if e.get("type") == "CHECKPOINT_REJECTED"]
        rec["rejected_count_raw"] = len(rejected)
        rec["rejected_reasons"] = dict(collections.Counter(e.get("reason") for e in rejected))
        rec["rejected_slots"] = [{"slot": e.get("slot"), "reason": e.get("reason"),
                                  "detail": e.get("detail")} for e in rejected]
        rb = [e for e in ev if e.get("type") == "ROLLBACK"]
        rec["rollback_count_raw"] = len(rb)
        rec["rollbacks"] = [{"from_generation": e.get("from_generation"),
                             "to_generation": e.get("to_generation"),
                             "slot": e.get("slot"), "event_seq": e.get("event_seq")} for e in rb]
        rec["genesis_positions"] = [i for i, e in enumerate(ev) if e.get("type") == "GENESIS"]
        rec["genesis_generations"] = [e.get("generation") for e in ev if e.get("type") == "GENESIS"]
        nvc = [i for i, e in enumerate(ev) if e.get("type") == "NO_VALID_CHECKPOINT"]
        rec["no_valid_checkpoint_positions"] = nvc
        rec["no_valid_checkpoint_present"] = len(nvc) > 0
        rec["error_events"] = [dict(e) for e in ev if e.get("type") == "ERROR"]
        # GENESIS occurring after the first START of a later (restart) phase?
        starts = [i for i, e in enumerate(ev) if e.get("type") == "START"]
        rec["start_positions"] = starts
        if len(starts) > 1:
            later_start = starts[1]
            rec["genesis_after_restart"] = any(i > later_start for i in rec["genesis_positions"])
        else:
            rec["genesis_after_restart"] = False
        # per-phase STOPs: a run that ended with a fatal error must not have a 2nd STOP
        rec["stop_count"] = types.get("STOP", 0)
        rec["restored_count"] = types.get("RESTORED", 0)
        rec["replay_count"] = types.get("REPLAY", 0)
        # highest generation seen
        gens = [e.get("generation") for e in ev if isinstance(e.get("generation"), int)]
        rec["max_generation_in_events"] = max(gens) if gens else None

    # ---- slots ----
    rec["slots"] = scan_slots(run_dir)
    rec["bad_slots"] = [s for s in rec["slots"] if s["issues"]]
    rec["slot_count"] = len(rec["slots"])
    # organism_id consistency across slots + final_state
    oids = [s.get("meta_organism_id") for s in rec["slots"] if s.get("meta_organism_id")]
    rec["slot_organism_ids"] = sorted(set(oids))
    fs_oid = rec.get("final_state_organism_id")
    rec["organism_id_consistent"] = (
        bool(oids) and len(set(oids)) == 1 and (fs_oid is None or fs_oid in oids))

    # ---- delete_all stage reproduction ----
    if suite == "b0d" and name == "delete_all":
        stages = rec.get("run_meta", {}).get("stages", {}) or {}
        ph1 = stages.get("phase1") or {}
        rec["stage_repro"] = {}
        if ph1:
            rec["stage_repro"]["declared_output_sha256"] = ph1.get("output_sha256")
            rec["stage_repro"]["declared_state_sha256"] = ph1.get("state_sha256")
            rec["stage_repro"]["declared_max_seq"] = ph1.get("max_seq")
            rec["stage_repro"]["current_output_sha256"] = rec.get("output_sha256")
            rec["stage_repro"]["current_state_sha256"] = rec.get("final_state_sha256")
            rec["stage_repro"]["output_sha256_matches_declared"] = (
                rec.get("output_sha256") == ph1.get("output_sha256"))
            rec["stage_repro"]["state_sha256_matches_declared"] = (
                rec.get("final_state_sha256") == ph1.get("state_sha256"))
            # independently reconstruct: output rows with seq <= max_seq, keep original line bytes
            try:
                lines = open(op, "rb").readlines()
                keep = []
                for ln in lines:
                    try:
                        j = json.loads(ln.decode("utf-8"))
                    except Exception:  # noqa: BLE001
                        break
                    if isinstance(j.get("seq"), int) and j["seq"] <= ph1.get("max_seq", 0):
                        keep.append(ln)
                    else:
                        break
                rec["stage_repro"]["recomputed_prefix_sha256"] = sha256_bytes(b"".join(keep))
                rec["stage_repro"]["prefix_rows"] = len(keep)
                rec["stage_repro"]["prefix_matches_declared"] = (
                    rec["stage_repro"]["recomputed_prefix_sha256"] == ph1.get("output_sha256"))
            except Exception as exc:  # noqa: BLE001
                rec["stage_repro"]["prefix_error"] = str(exc)

    return rec


def main():
    if not os.path.isdir(OUT_DIR):
        os.makedirs(OUT_DIR, exist_ok=True)
    runs = enumerate_runs()
    results = []
    for suite, seed, name, d in runs:
        if not os.path.isdir(d):
            results.append({"suite": suite, "seed": seed, "run": name, "dir": d,
                            "missing_dir": True})
            continue
        results.append(analyse(d, suite, seed, name))
    out = os.path.join(OUT_DIR, "recompute_raw.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("written", out, "runs=", len(results))
    return results


if __name__ == "__main__":
    main()
