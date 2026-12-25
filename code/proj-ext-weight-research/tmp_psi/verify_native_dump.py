# 47号步骤2 收尾：全量完整性核对 + 汇总（把试跑 prompt_000 并入总账）。
# 核对：每目录 manifest 记录数=文件数、尺寸=ne 乘积×4、40 层名单齐全（对照 activations_long4 家族）。
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from analyze_activations import Snapshot
from run_native_dump import (DUMP, HELDOUT, SUMMARY, FILTERS, layer_coverage,
                             token_count, spot_check, free_phys_mb,
                             running_source_instances, dump_bytes)


def main():
    prompts = json.loads((DUMP / "prompts_capture.json").read_text(encoding="utf-8"))
    dirs = sorted(p for p in DUMP.iterdir() if p.is_dir() and p.name.startswith("prompt_")
                  and not p.name.endswith("_interrupted_migration"))
    per_prompt = []
    tensor_name_counts = {}
    total_bytes = 0
    started = time.monotonic()
    for directory in dirs:
        status_file = directory / "status.json"
        status = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {}
        entry = {"directory": directory.name, "status": status.get("status", "no_status")}
        try:
            snapshot = Snapshot(directory)
            report = snapshot.report()
            snapshot.require_valid()
            files = list(directory.glob("*.f32"))
            entry["records"] = report["records"]
            entry["f32_files"] = len(files)
            entry["records_equal_files"] = report["records"] == len(files)
            entry["size_mismatches"] = report["size_mismatches"]
            entry["counter_resets"] = report["counter_resets"]
            problems = layer_coverage(snapshot)
            entry["missing_layer_tensors"] = problems
            entry["tokens"] = token_count(snapshot)
            entry["elapsed_s"] = status.get("elapsed_s")
            entry["bytes"] = sum(p.stat().st_size for p in files)
            total_bytes += entry["bytes"]
            entry["integrity"] = "pass" if (entry["records_equal_files"]
                                            and not report["errors"] and not problems) else "fail"
            for row in snapshot.rows:
                key = row["name"]
                tensor_name_counts[key] = tensor_name_counts.get(key, 0) + 1
        except Exception as error:
            entry["integrity"] = "fail"
            entry["error"] = str(error)
        per_prompt.append(entry)
    captured = [e for e in per_prompt if e.get("integrity") == "pass"]
    tokens_total = sum(e.get("tokens") or 0 for e in captured)
    # 每层张量数（40 层名单齐全时按家族给每层计数）
    per_layer = {}
    for layer in range(40):
        per_layer[layer] = {name: count for name, count in tensor_name_counts.items()
                            if name.endswith(f"-{layer}")}
    # 抽 3 个张量复核（取三个不同 prompt 各一张，跨短/中/长）
    picks = []
    if len(captured) >= 3:
        for idx in (0, len(captured) // 2, len(captured) - 1):
            directory = DUMP / captured[idx]["directory"]
            snapshot = Snapshot(directory)
            t = token_count(snapshot)
            checks = spot_check(snapshot, t)
            picks.append({"directory": captured[idx]["directory"], "checks": checks})
    elapsed_statuses = [e["elapsed_s"] for e in per_prompt if e.get("elapsed_s")]
    # 迁移与修复留痕（负责人令：C盘快满改道D；prompt_004 manifest 迁移竞态重建）
    migration = {
        "original_root": r"C:\权重研究\reverse_35b\activations_native_20261208",
        "moved_to_d_by": "coordinator robocopy /MOVE (prompts 000-004) + this agent (005/006, interrupted 007)",
        "prompt_004_manifest_repair": str(DUMP / "prompt_004_dialogue_04" / "manifest_repair_note.json"),
        "interrupted_dir_kept": str(DUMP / "prompt_007_dialogue_07_interrupted_migration"),
        "c_old_dir_removed": True,
    }
    summary = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "47号施工步骤2：35B instruct 原生编译采集；源模型激活证据，非生命能力测试",
        "dump_root": str(DUMP),
        "prompts_file": str(DUMP / "prompts_capture.json"),
        "prompt_count_requested": len(prompts),
        "prompt_dirs_found": len(dirs),
        "captured_and_verified": len(captured),
        "failed_or_skipped": [e for e in per_prompt if e.get("integrity") != "pass"],
        "tokens_total": tokens_total,
        "records_total": sum(e.get("records", 0) for e in per_prompt),
        "f32_files_total": sum(e.get("f32_files", 0) for e in per_prompt),
        "dump_bytes_total": total_bytes,
        "integrity_all_records_equal_files": all(e.get("records_equal_files") for e in captured),
        "integrity_all_sizes_match_ne": all(e.get("size_mismatches") == 0 for e in captured),
        "integrity_no_counter_resets": all(e.get("counter_resets") == 0 for e in captured),
        "layer_coverage_all_40_complete": all(not e.get("missing_layer_tensors") for e in captured),
        "tensor_count_per_layer": per_layer,
        "spot_checks": picks,
        "heldout_file": str(HELDOUT),
        "heldout_count": len(json.loads(HELDOUT.read_text(encoding="utf-8"))),
        "heldout_not_captured": True,
        "filters": FILTERS,
        "capture_elapsed_sum_s": round(sum(elapsed_statuses), 1) if elapsed_statuses else None,
        "capture_elapsed_max_s": max(elapsed_statuses) if elapsed_statuses else None,
        "verify_elapsed_s": round(time.monotonic() - started, 1),
        "free_phys_mb_now": free_phys_mb(),
        "source_instances_running": running_source_instances(),
        "read_convention": "ne=[dim,T,1,1] 落盘行主序，读取 reshape(-1,dim)；beta_sigmoid ne=[1,32,T,1] → (T,32)",
        "migration": migration,
        "per_prompt": per_prompt,
    }
    if SUMMARY.exists():
        SUMMARY.unlink()  # 只覆盖本任务自己刚写的汇总，不动任何旧证据
    with SUMMARY.open("x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    brief = {k: summary[k] for k in (
        "captured_and_verified", "tokens_total", "records_total", "f32_files_total",
        "dump_bytes_total", "integrity_all_records_equal_files", "integrity_all_sizes_match_ne",
        "integrity_no_counter_resets", "layer_coverage_all_40_complete",
        "capture_elapsed_sum_s", "free_phys_mb_now", "source_instances_running")}
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    ok = (summary["captured_and_verified"] == summary["prompt_count_requested"]
          and summary["integrity_all_records_equal_files"]
          and summary["layer_coverage_all_40_complete"])
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())