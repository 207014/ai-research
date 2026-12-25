# 47号施工步骤2：instruct 真实工作激活顺序采集（54 prompt，每 prompt 独立目录）。
# 复用 run_diverse_dump 的执行/请求/日志约定与 analyze_activations.Snapshot 完整性核对，
# 过滤名单 = run_long_dump（GDN 全集，对照 activations_long4）∪ run_diverse_dump FILTERS
#            ∪ {ffn_out, l_last, result_norm, result_output}（40层输出对+末层 norm+logits）。
# 纪律：顺序单实例；每 prompt 进程完成即退；300 秒超时杀净后跳过并记录；不覆盖旧目录。
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

torch.set_num_threads(18)  # 负责人性能纪律：20 线程用 18
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I 下仍可导入同目录设施
from analyze_activations import Snapshot

EXE = Path(r"C:\aimodels\llama.cpp\build\bin\Release\llama-eval-callback.exe")
MODEL = Path(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
DUMP = Path(r"D:\权重研究_dump\activations_native_20261208")  # C盘快满,改道D(负责人令)
HELDOUT = Path(r"C:\权重研究\reverse_35b\native_heldout_20261208.json")
SUMMARY = Path(r"C:\权重研究\reverse_35b\native_dump_summary.json")

FILTERS = [
    # 锚定 $ 排除 (reshaped)/(view) 重复落盘（同一数据的视图，省一半磁盘）
    "model.input_embed$", "hc_init$", "hc_inject",
    "hc_mixed-\\d+$",                      # 每层 attn 侧+ffn 侧两个输入
    "l_last-\\d+$",                        # 每层 4 流残差输出
    "ffn_out-\\d+$", "ffn_moe_out-\\d+$",  # FFN 块输出 / MoE 输出
    "ffn_moe_topk", "ffn_moe_weights_norm",
    "linear_attn_out", "attn_output-\\d+$",
    # GDN（对照 activations_long4 名单）
    "q_conv_predelta", "k_conv_predelta", "v_conv_predelta",
    "beta_sigmoid", "a_softplus", "gate", "z-\\d+$", "final_output",
    # 末层 norm + logits
    "result_norm$", "result_output$",
]
# 注：state_predelta(63MB/prompt 固定)、conv_output_silu、hc_combine 不在 47号需求名单，
# 且 l_last 已含 combine 后残差；为把 54 prompt 总量压进 C 盘 40GB 余量而略去。

GDN_LAYERS = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18,
              20, 21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38]
ATTN_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
PS_TIMEOUT = 300  # 单 prompt 超 5 分钟跳过并记录
CTX = 768
# C 盘余量 40GB：5.19MB/token × ~4600 token ≈ 24GB + 54×1MB logits；30GB 硬顶防写满盘
DISK_BUDGET_BYTES = 30 * 1024**3


def dump_bytes():
    return sum(p.stat().st_size for p in DUMP.rglob("*.f32"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def running_source_instances():
    check = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         "@(Get-Process -Name 'llama-server','llama-eval-callback' -ErrorAction SilentlyContinue).Count"],
        capture_output=True, text=True, check=True,
    )
    return int(check.stdout.strip())


def free_phys_mb():
    check = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)"],
        capture_output=True, text=True, check=True,
    )
    return int(check.stdout.strip())


def command_for(prompt):
    command = [str(EXE), "-m", str(MODEL), "-p", prompt, "-ngl", "99",
               "-c", str(CTX), "-b", str(CTX), "-n", "0", "-t", "18"]
    for name in FILTERS:
        command.extend(["--tensor-filter", name])
    return command


def layer_coverage(snapshot):
    """40 层名单齐全核对：逐层输入(hc_mixed)/输出(l_last,ffn_out)+GDN/attn 专属张量。"""
    names = {row["name"] for row in snapshot.rows}
    problems = []

    def need(name):
        if name not in names:
            problems.append(name)

    need("model.input_embed")
    need("hc_init")
    need("result_norm")
    need("result_output")
    for layer in range(40):
        need(f"hc_mixed-{layer}")
        need(f"l_last-{layer}")
        need(f"ffn_out-{layer}")
        need(f"ffn_moe_topk-{layer}")
        need(f"ffn_moe_weights_norm-{layer}")
        need(f"ffn_moe_out-{layer}")
    for layer in GDN_LAYERS:
        for stem in ("beta_sigmoid", "gate", "a_softplus", "q_conv_predelta",
                     "k_conv_predelta", "v_conv_predelta", "z", "final_output",
                     "linear_attn_out", "attn_output"):
            need(f"{stem}-{layer}")
    for layer in ATTN_LAYERS:
        for stem in ("gate_reshaped", "gate_sigmoid", "attn_output"):
            need(f"{stem}-{layer}")
    return problems


def token_count(snapshot):
    rows = snapshot.matches("model.input_embed")
    if rows and rows[0]["ne"][2] == 1:
        return rows[0]["ne"][1]
    rows = snapshot.matches("hc_mixed-0")
    full = [r for r in rows if r["ne"][2] == 1 and r["ne"][1] > 1]
    return full[0]["ne"][1] if full else None


def spot_check(snapshot, tokens):
    """抽 3 张量：hc_mixed-0 / beta_sigmoid-0 / result_output。非零、无 NaN/Inf、量级合理。
    取向陷阱已验：ne=[dim,T,1,1] 落盘行主序，reshape(-1,dim)。"""
    picks = [
        ("hc_mixed-0", lambda a: (tokens, 2048)),
        ("beta_sigmoid-0", lambda a: (tokens, 32)),
        ("result_output", lambda a: (1, 248320)),
    ]
    results = []
    for name, shape_fn in picks:
        rows = snapshot.matches(name)
        if not rows:
            results.append({"name": name, "status": "missing"})
            continue
        row = rows[0]
        flat = np.fromfile(snapshot.directory / row["file"], dtype=np.float32)
        # 行主序落盘 = reversed(ne)；[dim,T,1,1]→(T,dim)，[1,32,T,1]→(T,32)
        array = flat.reshape(tuple(reversed(row["ne"]))).reshape(-1, row["ne"][0]) \
            if row["ne"][0] > 1 else flat.reshape(tokens, -1)
        finite = bool(np.isfinite(array).all())
        nonzero_frac = float((array != 0).mean())
        entry = {
            "name": name, "file": row["file"], "ne": row["ne"],
            "shape_rowmajor": list(array.shape),
            "expected_shape": list(shape_fn(array)),
            "finite": finite, "nonzero_fraction": nonzero_frac,
            "min": float(array.min()), "max": float(array.max()),
            "abs_mean": float(np.abs(array).mean()),
        }
        ok = finite and nonzero_frac > 0.5 and array.shape == tuple(shape_fn(array))
        if name == "beta_sigmoid-0":
            ok = ok and 0.0 <= entry["min"] and entry["max"] <= 1.0
        if name == "result_output":
            ok = ok and entry["max"] < 100.0
        entry["status"] = "ok" if ok else "suspect"
        results.append(entry)
    return results


def capture_one(index, item, executable_hash):
    directory = DUMP / f"prompt_{index:03d}_{item['id']}"
    directory.mkdir(exist_ok=False)
    prompt = item["text"]
    command = command_for(prompt)
    write_json(directory / "request.json", {
        "prompt_index": index, "prompt_id": item["id"], "category": item["category"],
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "source": {k: v for k, v in item.items() if k in ("source", "line", "char_start", "char_end")},
        "command": command, "executable_sha256": executable_hash,
        "model_path": str(MODEL), "model_size": MODEL.stat().st_size,
        "model_mtime_ns": MODEL.stat().st_mtime_ns,
        "scope": "source model activation evidence for native compilation, not a life capability test",
    })
    print(f"[{index + 1}/54] {directory.name} ({len(prompt)} chars)", flush=True)
    environment = dict(os.environ, LLAMA_DUMP_DIR=str(directory))
    started = time.monotonic()
    status = {"prompt_index": index, "prompt_id": item["id"], "category": item["category"],
              "directory": str(directory)}
    try:
        with (directory / "stdout.log").open("wb") as stdout, \
             (directory / "stderr.log").open("wb") as stderr:
            try:
                result = subprocess.run(command, env=environment, stdout=stdout, stderr=stderr,
                                        timeout=PS_TIMEOUT, check=False)
            except subprocess.TimeoutExpired:
                subprocess.run(["taskkill", "/F", "/IM", "llama-eval-callback.exe"],
                               capture_output=True, check=False)
                time.sleep(3)
                status.update(status="skipped_timeout", elapsed_s=round(time.monotonic() - started, 2))
                write_json(directory / "status.json", status)
                return status
        status["elapsed_s"] = round(time.monotonic() - started, 2)
        status["returncode"] = result.returncode
        if result.returncode != 0:
            status.update(status="failed", error=f"exit code {result.returncode}")
            write_json(directory / "status.json", status)
            return status
        snapshot = Snapshot(directory)
        status["integrity"] = snapshot.report()
        snapshot.require_valid()
        problems = layer_coverage(snapshot)
        status["missing_layer_tensors"] = problems
        status["tokens"] = token_count(snapshot)
        if problems:
            status.update(status="failed", error=f"layer coverage missing {len(problems)} names")
            write_json(directory / "status.json", status)
            return status
        status["spot_check"] = spot_check(snapshot, status["tokens"])
        bad = [c for c in status["spot_check"] if c["status"] != "ok"]
        status["status"] = "captured" if not bad else "captured_spotcheck_suspect"
    except Exception as error:
        status.update(status="failed", error=str(error))
    write_json(directory / "status.json", status)
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--only", type=int, help="capture just this prompt index (pilot)")
    parser.add_argument("--from-index", type=int, default=0, help="resume from this prompt index")
    options = parser.parse_args()
    prompts = json.loads((DUMP / "prompts_capture.json").read_text(encoding="utf-8"))
    if not options.execute:
        print(json.dumps({"mode": "dry_run", "prompts": len(prompts), "filters": FILTERS,
                          "output_root": str(DUMP), "ctx": CTX, "timeout_s": PS_TIMEOUT,
                          "layout": "prompt_NNN_<id>/{request.json,manifest.jsonl,*.f32,stdout.log,stderr.log,status.json}",
                          "existing_dumps_modified": False}, ensure_ascii=False, indent=2))
        return 0
    if not EXE.is_file() or not MODEL.is_file():
        raise FileNotFoundError("Source executable or GGUF is missing")
    if running_source_instances():
        raise RuntimeError("A source model is already running; concurrent loading is disabled")
    executable_hash = hashlib.sha256(EXE.read_bytes()).hexdigest()
    indices = [options.only] if options.only is not None else range(options.from_index, len(prompts))
    started_all = time.monotonic()
    free_before = free_phys_mb()
    statuses = []
    log_path = DUMP / "run_status.jsonl"
    with log_path.open("a", encoding="utf-8") as log:
        for index in indices:
            used = dump_bytes()
            if used > DISK_BUDGET_BYTES:
                status = {"prompt_index": index, "prompt_id": prompts[index]["id"],
                          "status": "skipped_disk_budget", "dump_bytes_used": used}
                statuses.append(status)
                log.write(json.dumps(status, ensure_ascii=False) + "\n")
                log.flush()
                print(f"    -> disk budget {used/1e9:.1f}GB reached, skipping rest", flush=True)
                continue
            status = capture_one(index, prompts[index], executable_hash)
            statuses.append(status)
            log.write(json.dumps(status, ensure_ascii=False) + "\n")
            log.flush()
            print(f"    -> {status['status']} in {status.get('elapsed_s')}s, "
                  f"tokens={status.get('tokens')}, free={free_phys_mb()}MB", flush=True)
    elapsed = round(time.monotonic() - started_all, 2)
    captured = [s for s in statuses if s["status"].startswith("captured")]
    summary = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "47号施工步骤2：35B instruct 原生编译采集；源模型激活证据，非生命能力测试",
        "dump_root": str(DUMP),
        "prompts_file": str(DUMP / "prompts_capture.json"),
        "heldout_file": str(HELDOUT),
        "heldout_count": len(json.loads(HELDOUT.read_text(encoding="utf-8"))),
        "prompt_count_requested": len(indices) if isinstance(indices, list) else len(prompts),
        "captured": len(captured),
        "failed_or_skipped": [
            {"prompt_id": s["prompt_id"], "status": s["status"], "error": s.get("error")}
            for s in statuses if not s["status"].startswith("captured")],
        "tokens_total": sum(s.get("tokens") or 0 for s in captured),
        "records_total": sum(s["integrity"]["records"] for s in captured if "integrity" in s),
        "filters": FILTERS,
        "integrity_all_structurally_valid": all(
            s.get("integrity", {}).get("status") == "structurally_valid" for s in captured),
        "layer_coverage_all_complete": all(not s.get("missing_layer_tensors") for s in captured),
        "spot_checks_ok": all(
            all(c["status"] == "ok" for c in s.get("spot_check", [])) for s in captured),
        "elapsed_total_s": elapsed,
        "free_phys_mb_before": free_before,
        "free_phys_mb_after": free_phys_mb(),
        "source_instances_after": running_source_instances(),
        "executable_sha256": executable_hash,
        "model_path": str(MODEL),
        "note": "ne 写作 [dim,T,1,1]，落盘行主序，读取须 reshape(-1,dim)（取向陷阱已验）",
    }
    if SUMMARY.exists():
        raise RuntimeError("summary already exists; refusing to overwrite")
    write_json(SUMMARY, summary)
    print(json.dumps({k: summary[k] for k in (
        "captured", "tokens_total", "records_total", "integrity_all_structurally_valid",
        "layer_coverage_all_complete", "spot_checks_ok", "elapsed_total_s",
        "free_phys_mb_after", "source_instances_after")}, ensure_ascii=False, indent=2), flush=True)
    return 0 if len(captured) == len(statuses) else 2


if __name__ == "__main__":
    raise SystemExit(main())