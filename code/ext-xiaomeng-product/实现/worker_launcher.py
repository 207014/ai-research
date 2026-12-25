# -*- coding: utf-8 -*-
"""
worker_launcher.py — 统一子进程 worker（阶段0-B，学习改造 v0.2 仲裁2/仲裁9）

设计目标（施工方案 v0.2 §仲裁2 单协议 worker_launcher + T9 §三 子进程范式）：
  主进程启动 0 影响（不 import torch）；重型训练/推理在本子进程内执行。
  协议完全复制 TTS 成熟范式（tts_worker.py JSON 行 over stdin/stdout）——
  原有：懒加载、JSON 行协议、UTF-8 加固、优雅退出、BrokenPipe 自愈，不造新协议。

通信协议：JSON 行 over stdin/stdout
  请求 → {"id": str, "method": str, "kind": str, ...params}
  响应 → {"id": str, "status": "ok"|"error", ...result}

方法（当前实现）：
  - ping: 健康检查（返回进程信息）
  - echo: 往返测试（返回原样数据）
  - shutdown: 优雅退出（返回 ok 后退出进程，退出码 0）
  - generate / compose / complete / chat : 语言生成类（kind=language，懒加载 lm_ckpt_best.pt）
  - train_launch / train_status            : 训练任务类（kind=train；2026-08-23 实装——
      train_launch 异步 spawn 训练子进程（Popen，独立于主循环），立即返回 task_id；
      train_status 轮询存活/退出码/日志尾部（_TRAIN_TASKS 跟踪表））。

Worker 类型注册表（kind → 派发目标）：
  feature / train / abstraction / generate
  类型注册：vision / audio / language / skill

资源令牌：resource_arbiter 注入点在 worker_client 侧预留（TODO 对接仲裁6），
  本 worker 进程按请求执行，令牌领取由主进程代理统一管理。

红线：本文件为新建文件，不修改任何现有模块（main.py/tts.py/tts_worker.py 等零改动）。
"""

import json
import os
import subprocess
import sys
import time
import traceback

# ── 协议常量（与 TTS 范式一致） ──────────────────────────────────────
PROTOCOL_VERSION = "1.0"

# ── Worker 类型注册表（阶段0-B：注册表就绪，具体实现后续阶段挂载） ─────
# kind 值域（仲裁2）：feature | train | abstraction | generate
VALID_KINDS = ("feature", "train", "abstraction", "generate")

# worker 类型（仲裁2 注册表：vision/audio/language/skill + feature 加工型）
WORKER_TYPES = ("vision", "audio", "language", "skill", "feature")

# 进程启动时间（ping 返回，诊断用）
_START_TIME = time.time()

# ── 训练任务跟踪表（train_launch/train_status，2026-08-23 实装） ─────
# task_id → {"proc": Popen, "log_path": str, "started_at": float,
#            "script": str, "args": list}
# 训练子进程独立于 worker 主循环（异步 spawn，不阻塞其他请求）。
_TRAIN_TASKS = {}
_TRAIN_LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_logs")
_TRAIN_TAIL_LINES = 20

# ── LM 推理懒加载缓存（图纸 P2-L5：推理移 worker，torch 只在子进程内）──
# 默认指向后训练最终 ckpt（P0-1：换脑目标路径）；可被环境变量 XIAOMENG_LM_CKPT 覆盖
_LM_CKPT_PATH = os.environ.get(
    "XIAOMENG_LM_CKPT",
    r"C:\AI\xiaomeng成品\实现\models\lang_model\ckpt_final.pt",
)
_lm_cache = {"model": None, "tok": None}


def _load_b0lm(path: str):
    """加载 B0LM 模型（新架构，d1920/L26/ff5120/qk_norm/pre-LN，P0-1/P0-2）。
    strict=False 忽略 mtp_heads.* 键（P0-2）。返回 (B0LM, CharTokenizer) 或 None。
    """
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from lm_model import B0LM, CharTokenizer
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    tok = CharTokenizer(vocab_size=cfg.get("vocab_size", 24000))
    vd = ckpt.get("vocab", {})
    if isinstance(vd, dict) and "itos" in vd and vd["itos"]:
        tok._itos = list(vd["itos"])
        tok._stoi = {s: i for i, s in enumerate(tok._itos)}
        tok._specials = None
    model = B0LM(tok, cfg=cfg, device="cpu")
    model.load(path)  # 内部 strict=False + int4 自动反量化
    return model, tok


def _load_minilm(path: str):
    """加载 MiniLM 模型（旧架构，回滚路径，P1-3 防重训保障）。"""
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from lm_model import MiniLM, CharTokenizer
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    tok = CharTokenizer(vocab_size=cfg.get("vocab_size", 15696))
    vd = ckpt.get("vocab", {})
    if isinstance(vd, dict) and "itos" in vd:
        tok._itos = list(vd["itos"])
        tok._stoi = {s: i for i, s in enumerate(tok._itos)}
    model = MiniLM(tok, cfg=cfg, device="cpu")
    model.load(path)
    return model, tok


def _get_lm():
    """懒加载 LM 模型：(B0LM|MiniLM, CharTokenizer)；失败返回 None。
    torch 仅在首次 LM 请求时才 import（主进程零 torch 约束不变，P0-4）。
    加载顺序：先 B0LM（新架构），失败则回滚 MiniLM（旧版，P1-3 防重训保障）。
    """
    if _lm_cache["model"] is not None:
        return _lm_cache["model"], _lm_cache["tok"]
    if not os.path.exists(_LM_CKPT_PATH):
        sys.stderr.write(f"[worker_launcher] LM ckpt 不存在: {_LM_CKPT_PATH}\n")
        sys.stderr.flush()
        return None
    import torch  # 子进程内 import（主进程/worker 顶层零 torch）
    # 1) 尝试 B0LM 加载（新架构，P0-1）
    try:
        model, tok = _load_b0lm(_LM_CKPT_PATH)
        _lm_cache["model"] = model
        _lm_cache["tok"] = tok
        sys.stderr.write(
            f"[worker_launcher] B0LM 加载完成: {model.param_count()/1e6:.2f}M, "
            f"vocab={tok.vocab_size()}\n"
        )
        sys.stderr.flush()
        return model, tok
    except Exception as e:
        sys.stderr.write(f"[worker_launcher] B0LM 加载失败，回滚 MiniLM: {e}\n")
        sys.stderr.flush()
    # 2) 回滚 MiniLM（旧版，P1-3 防重训保障）
    try:
        model, tok = _load_minilm(_LM_CKPT_PATH)
        _lm_cache["model"] = model
        _lm_cache["tok"] = tok
        sys.stderr.write(
            f"[worker_launcher] MiniLM 加载完成: {model.param_count()/1e6:.2f}M, "
            f"vocab={tok.vocab_size()}\n"
        )
        sys.stderr.flush()
        return model, tok
    except Exception as e2:
        sys.stderr.write(f"[worker_launcher] MiniLM 加载也失败: {e2}\n")
        sys.stderr.flush()
        return None


def _handle_request(req: dict) -> dict:
    """处理一个请求（返回响应 dict；shutdown 由主循环负责退出）"""
    method = req.get("method", "")
    req_id = req.get("id", "unknown")
    kind = req.get("kind", "")

    if method == "ping":
        return {
            "id": req_id,
            "status": "ok",
            "protocol_version": PROTOCOL_VERSION,
            "pid": os.getpid(),
            "uptime_s": round(time.time() - _START_TIME, 3),
            "python": sys.executable,
            "torch_loaded": "torch" in sys.modules,  # 应恒为 False（阶段0 验收）
            "worker_types": list(WORKER_TYPES),
            "valid_kinds": list(VALID_KINDS),
        }

    elif method == "echo":
        # 往返测试：原样返回 payload（无则空 dict）
        payload = req.get("payload", {})
        return {
            "id": req_id,
            "status": "ok",
            "echo": payload,
            "kind": kind,
            "received_at": time.time(),
        }

    elif method == "shutdown":
        sys.stderr.write(f"[worker_launcher] shutdown 请求，退出 (pid={os.getpid()})\n")
        sys.stderr.flush()
        return {"id": req_id, "status": "ok", "message": "shutting down"}

    # ── 预留方法签名（后续阶段实现，此处返回 not_implemented） ─────────
    elif method in ("generate", "compose", "complete", "chat"):
        # ── LM 推理（图纸 P2-L5"推理移 worker"落地：torch 在子进程内，主进程零 torch）──
        # 懒加载 lm_ckpt_best.pt → MiniLM → 对应方法 → 返回文本
        try:
            _lm_pair = _get_lm()
            if _lm_pair is None:
                return {
                    "id": req_id,
                    "status": "error",
                    "message": "LM 模型不可用（lm_ckpt_best.pt 缺失或加载失败）",
                    "kind": kind,
                }
            _lm, _lm_tok = _lm_pair
            text_in = req.get("message") or req.get("prompt") or req.get("prefix") or req.get("topic") or ""
            kwargs = dict(req.get("kwargs") or {})
            # ── 接线方案A（2026-08-30）：条件 token 注入在前缀组装处包一层 ──
            # 新增 wiring_layer.py（独立文件，forward/generate 本体零改动）。
            # 故障放行：接线层任何异常 → 回退原生成路径（不阻断、不静默猜测）。
            fn_map = {
                "chat": _lm.chat,
                "generate": _lm.generate,
                "complete": _lm.complete,
                "compose": _lm.compose,
            }
            method_fn = fn_map[method]
            try:
                from wiring_layer import wired_generate
                text_out, _wmeta = wired_generate(
                    text_in, method_fn, sample_fn=_lm.generate, **kwargs)
            except Exception:
                text_out = method_fn(text_in, **kwargs)
            return {
                "id": req_id,
                "status": "ok",
                "text": text_out,
                "kind": kind,
            }
        except Exception as _e:
            sys.stderr.write(f"[worker_launcher] LM {method} 异常: {_e}\n")
            sys.stderr.flush()
            return {
                "id": req_id,
                "status": "error",
                "message": f"LM {method} failed: {_e}",
                "kind": kind,
            }

    elif method in ("train_launch", "train_status"):
        # ── 训练任务（2026-08-23 实装：异步 spawn 训练子进程 + 状态跟踪）──
        # 此前为预留签名（not_implemented）→ 自学习"收件箱→神经参数训练"断链；
        # 现按 TTS 子进程范式：train_launch 立即返回 task_id（不阻塞主循环），
        # train_status 轮询子进程存活/退出码/日志尾部。训练子进程独立于
        # worker 主循环（Popen 异步），不占用本进程 stdin/stdout 协议。
        try:
            if method == "train_launch":
                task = req.get("task") or {}
                script = task.get("script") or ""
                args = list(task.get("args") or [])
                if not script or not os.path.exists(script):
                    return {
                        "id": req_id,
                        "status": "error",
                        "message": f"训练脚本不存在: {script}",
                        "kind": kind,
                    }
                # 子进程解释器：默认当前 python（同 venv），train_launch 后可覆盖
                py = task.get("python") or sys.executable
                task_id = task.get("task_id") or f"train-{int(time.time()*1000)}"
                os.makedirs(_TRAIN_LOG_DIR, exist_ok=True)
                log_path = os.path.join(_TRAIN_LOG_DIR, f"{task_id}.log")
                try:
                    with open(log_path, "w", encoding="utf-8") as log_f:
                        proc = subprocess.Popen(
                            [py, "-u", script, *args],
                            stdout=log_f, stderr=subprocess.STDOUT,
                            cwd=os.path.dirname(os.path.abspath(__file__)),
                        )
                except Exception as _spawn_e:
                    return {
                        "id": req_id,
                        "status": "error",
                        "message": f"训练子进程启动失败: {_spawn_e}",
                        "kind": kind,
                    }
                _TRAIN_TASKS[task_id] = {
                    "proc": proc,
                    "log_path": log_path,
                    "started_at": time.time(),
                    "script": script,
                    "args": args,
                    "python": py,
                }
                return {
                    "id": req_id,
                    "status": "ok",
                    "task_id": task_id,
                    "pid": proc.pid,
                    "log_path": log_path,
                    "kind": kind,
                    "message": f"训练已启动: {script}",
                }

            elif method == "train_status":
                task_id = req.get("task_id") or ""
                info = _TRAIN_TASKS.get(task_id)
                if info is None:
                    return {
                        "id": req_id,
                        "status": "error",
                        "message": f"未知 task_id: {task_id}",
                        "kind": kind,
                    }
                proc = info["proc"]
                rc = proc.poll()
                if rc is None:
                    state = "running"
                elif rc == 0:
                    state = "finished"
                else:
                    state = "failed"
                # 日志尾部（训练脚本每段 print → 实时可见）
                tail = ""
                try:
                    with open(info["log_path"], "r", encoding="utf-8",
                              errors="replace") as log_f:
                        lines = log_f.read().splitlines()
                    tail = "\n".join(lines[-_TRAIN_TAIL_LINES:])
                except Exception:
                    tail = ""
                return {
                    "id": req_id,
                    "status": "ok",
                    "task_id": task_id,
                    "state": state,
                    "exit_code": rc,
                    "pid": proc.pid,
                    "elapsed_s": round(time.time() - info["started_at"], 1),
                    "log_tail": tail,
                    "kind": kind,
                }
        except Exception as _train_e:
            sys.stderr.write(f"[worker_launcher] 训练请求异常: {_train_e}\n")
            sys.stderr.flush()
            return {
                "id": req_id,
                "status": "error",
                "message": f"train {method} failed: {_train_e}",
                "kind": kind,
            }

    else:
        return {
            "id": req_id,
            "status": "error",
            "message": f"unknown method: {method}",
        }


def _validate_kind(kind: str) -> str:
    """校验 kind 值域；非法返回 error"""
    if kind and kind not in VALID_KINDS:
        return f"invalid kind: {kind} (valid: {VALID_KINDS})"
    return ""


def _main_loop():
    """主循环：从 stdin 读 JSON 请求 → 处理 → 写 JSON 响应到 stdout（每行一个 JSON）"""
    # 显式 UTF-8（复制 TTS 范式：协议字节统一 UTF-8，防 Windows locale 差异）
    try:
        sys.stdin.reconfigure(encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    sys.stderr.write(f"[worker_launcher] 启动完成 (pid={os.getpid()})，等待请求...\n")
    sys.stderr.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            sys.stderr.write(f"[worker_launcher] JSON 解析错误: {e}\n")
            sys.stderr.flush()
            continue

        # kind 校验（仅当请求声明 kind 时）
        if req.get("kind"):
            kind_err = _validate_kind(req.get("kind", ""))
            if kind_err:
                resp = {
                    "id": req.get("id", "unknown"),
                    "status": "error",
                    "message": kind_err,
                }
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue

        try:
            resp = _handle_request(req)
        except Exception as e:
            sys.stderr.write(
                f"[worker_launcher] 请求处理异常: {e}\n{traceback.format_exc()}\n"
            )
            sys.stderr.flush()
            resp = {
                "id": req.get("id", "unknown"),
                "status": "error",
                "message": f"internal error: {e}",
            }

        resp_line = json.dumps(resp, ensure_ascii=False)
        sys.stdout.write(resp_line + "\n")
        sys.stdout.flush()

        # shutdown 后退出（优雅退出，退出码 0）
        if req.get("method") == "shutdown":
            break

    sys.stderr.write("[worker_launcher] 正常退出\n")
    sys.stderr.flush()


if __name__ == "__main__":
    # 顶层不 import torch（阶段0 验收：主进程/worker 侧 torch 均为 False）
    _main_loop()
    sys.exit(0)