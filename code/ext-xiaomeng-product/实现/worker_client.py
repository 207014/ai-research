# -*- coding: utf-8 -*-
"""
worker_client.py — 主进程子进程代理（阶段0-B，学习改造 v0.2 仲裁2/仲裁6/仲裁9）

设计目标（施工方案 v0.2 §仲裁2 统一 worker_client + T9 §3 子进程范式）：
  主进程零 torch；通过 JSON 行协议与 worker_launcher 子进程通信。
 协议/生命周期管理完全复制 TTS 成熟范式（tts.py TTSWorkerClient:149-323）：
   懒启动（首次请求拉起）→ 常驻复用 → shutdown 优雅退出 → 超时强杀 → BrokenPipe 自愈。

方法集（当前实现）：
  - ping()   : 健康检查往返
  - shutdown(): 优雅退出（等待子进程退出码 0；超时强杀）
  - echo(payload): 往返测试（验收用）

方法集（预留签名，后续阶段实现——语言生成/训练任务）：
  - generate() / compose() / complete() / chat()   : 语言生成（kind=generate）
  - train_launch() / train_status()                 : 训练任务（kind=feature|train|abstraction）

资源令牌：resource_arbiter 注入点预留（TODO 对接仲裁6 resource_arbiter 令牌池、
  并发 ≤3、单 worker ≤2 核/≤2GB/单批 ≤30min）；请求令牌领取由本代理统一管理，
  worker 进程本身不感知令牌。

红线：本文件为新建文件，不修改任何现有模块。
"""

import json
import os
import subprocess
import sys
import threading
import time
from typing import Optional, Any, Dict

# ── 子进程脚本自动定位（与 tts.py 同目录约定） ─────────────────────────
_WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker_launcher.py")

# 默认超时（秒）
DEFAULT_REQ_TIMEOUT_S = 30.0
DEFAULT_STOP_TIMEOUT_S = 5.0


class WorkerError(RuntimeError):
    """worker 通信/执行错误基类"""
    pass


class WorkerNotReadyError(WorkerError):
    """子进程未启动或不可用"""
    pass


class WorkerClient:
    """
    统一 worker 子进程代理（单协议，复制 TTSWorkerClient 生命周期）。
    """

    def __init__(self, worker_script: str = None, log_dir: str = None):
        """
        Args:
            worker_script: worker_launcher.py 路径（None = 自动定位同目录）
            log_dir: stderr 落盘目录（None = <项目>/09_临时）
        """
        self._worker_script = worker_script or _WORKER_SCRIPT
        if not os.path.exists(self._worker_script):
            raise FileNotFoundError(
                f"worker_launcher.py 未找到: {self._worker_script}"
            )

        # stderr 落盘目录（避免 pipe buffer 满阻塞子进程——TTS 经验）
        if log_dir is None:
            log_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "09_临时",
            )
        self._log_dir = log_dir
        self._stderr_file = None

        self._process: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._req_id = 0
        self._start_time: Optional[float] = None
        self._request_timeout_s = DEFAULT_REQ_TIMEOUT_S

        # ── resource_arbiter 注入点（TODO 对接仲裁6） ────────────────
        # 规划：resource_arbiter 提供 acquire_token(kind)/release_token()，
        # 本代理在所有 request*() 前 acquire、完成后 release；
        # 数值见 resources.yaml v0.2（并发 ≤3、单 worker ≤2 核/≤2GB/单批 ≤30min）。
        self.resource_arbiter = None  # TODO: 注入 resource_arbiter 实例（仲裁6）

    # =================================================================
    # 进程生命周期
    # =================================================================

    @property
    def is_running(self) -> bool:
        """子进程是否在运行"""
        if self._process is None:
            return False
        if self._process.poll() is not None:
            return False  # 已退出
        return True

    @property
    def pid(self) -> Optional[int]:
        """子进程 PID（未启动返回 None）"""
        return self._process.pid if self._process is not None else None

    def start(self):
        """启动子进程（懒启动：首次请求前调用或由 request 隐式触发）"""
        with self._lock:
            if self.is_running:
                return

            if not os.path.exists(self._worker_script):
                raise FileNotFoundError(
                    f"worker_launcher.py 未找到: {self._worker_script}"
                )

            os.makedirs(self._log_dir, exist_ok=True)
            stderr_log = os.path.join(self._log_dir, "worker_launcher_stderr.log")
            self._stderr_file = open(stderr_log, "a", encoding="utf-8")

            self._process = subprocess.Popen(
                [sys.executable, self._worker_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_file,
                text=True,
                encoding="utf-8",      # 协议字节统一 UTF-8（含中文）
                errors="replace",
                bufsize=1,             # 行缓冲
            )
            self._start_time = time.time()
            print(f"[WorkerClient] 子进程已启动 (PID={self._process.pid}), stderr→{stderr_log}")

    def stop(self, timeout: float = DEFAULT_STOP_TIMEOUT_S) -> Optional[int]:
        """优雅退出（send shutdown → 等待退出；超时强杀）。返回退出码。"""
        with self._lock:
            if self._process is None:
                return None
            exit_code: Optional[int] = None
            try:
                try:
                    self._send_raw({"id": self._next_id(), "method": "shutdown"})
                except WorkerNotReadyError:
                    pass  # 已死，直接回收
                exit_code = self._process.wait(timeout=timeout)
            except Exception:
                # 超时 → 强杀
                try:
                    self._process.kill()
                    exit_code = self._process.wait(timeout=min(timeout, 3.0))
                except Exception:
                    exit_code = None
            finally:
                self._close_pipe()
            print(f"[WorkerClient] 子进程已停止 (exit={exit_code})")
            return exit_code

    def _close_pipe(self):
        """关闭管道与 stderr 文件句柄（幂等）"""
        if self._process is not None:
            for pipe in (self._process.stdin, self._process.stdout):
                try:
                    if pipe is not None:
                        pipe.close()
                except Exception:
                    pass
            self._process = None
        if self._stderr_file is not None:
            try:
                self._stderr_file.close()
            except Exception:
                pass
            self._stderr_file = None

    def __del__(self):
        try:
            self.stop(timeout=2.0)
        except Exception:
            pass

    # =================================================================
    # 协议层（复制 TTS JSON 行协议）
    # =================================================================

    def _next_id(self) -> str:
        self._req_id += 1
        return f"req_{self._req_id}"

    def _send_raw(self, req: dict) -> dict:
        """发送请求并等待响应（不获取锁，由调用者保证）"""
        if not self.is_running:
            raise WorkerNotReadyError("Worker 子进程未启动")

        req_line = json.dumps(req, ensure_ascii=False)
        try:
            self._process.stdin.write(req_line + "\n")
            self._process.stdin.flush()
        except BrokenPipeError:
            self._process = None
            raise WorkerNotReadyError("Worker 管道中断（子进程可能崩溃）")

        try:
            resp_line = self._process.stdout.readline()
        except Exception:
            self._process = None
            raise WorkerNotReadyError("Worker 管道读取失败（子进程可能崩溃）")

        if not resp_line:
            self._process = None
            raise WorkerNotReadyError("Worker 无响应（子进程可能崩溃）")

        try:
            return json.loads(resp_line.strip())
        except json.JSONDecodeError:
            raise WorkerError(f"Worker 返回非 JSON: {resp_line[:200]}")

    def request(self, method: str, **params) -> dict:
        """
        通用请求入口：确保子进程运行时发送请求并校验响应。
        resource_arbiter 令牌领取/释放在此挂钩（TODO 仲裁6）。
        """
        if self.resource_arbiter is not None:
            self.resource_arbiter.acquire_token(kind=params.get("kind", "feature"))
        try:
            if not self.is_running:
                self.start()
            req = {"id": self._next_id(), "method": method}
            req.update(params)
            with self._lock:
                resp = self._send_raw(req)
            if resp.get("status") == "error":
                raise WorkerError(f"Worker 返回错误: {resp.get('message', 'unknown')}")
            return resp
        finally:
            if self.resource_arbiter is not None:
                self.resource_arbiter.release_token()

    # =================================================================
    # 方法集（当前实现）
    # =================================================================

    def ping(self) -> dict:
        """健康检查（往返验证子进程活性与协议）"""
        return self.request("ping")

    def echo(self, payload: Any = None, kind: str = "") -> dict:
        """往返测试：payload 原样返回（验收用）"""
        return self.request("echo", payload=payload, kind=kind)

    def shutdown(self, timeout: float = DEFAULT_STOP_TIMEOUT_S) -> Optional[int]:
        """优雅退出（验收断言退出码 0）"""
        return self.stop(timeout=timeout)

    # =================================================================
    # 方法集（2026-08-23：generate 系 + train 系全部实装，非预留）
    # =================================================================

    def generate(self, prompt: str, **kwargs) -> dict:
        """语言生成（kind=generate；生成参数经 kwargs 嵌套透传 worker_launcher。

        M1 修复（t45）：此前 **kwargs 平铺请求顶层，launcher 只读 req["kwargs"]（恒空）→
        参数被静默丢弃（max_new_tokens/temperature 等走默认）。现嵌套为 kwargs=dict。
        """
        return self.request("generate", prompt=prompt, kind="generate",
                            kwargs=dict(kwargs))

    def compose(self, topic: str, **kwargs) -> dict:
        """作文生成（kind=generate；参数嵌套透传，见 generate 注）"""
        return self.request("compose", topic=topic, kind="generate",
                            kwargs=dict(kwargs))

    def complete(self, prefix: str, **kwargs) -> dict:
        """续写（kind=generate；参数嵌套透传，见 generate 注）"""
        return self.request("complete", prefix=prefix, kind="generate",
                            kwargs=dict(kwargs))

    def chat(self, message: str, context: dict = None, **kwargs) -> dict:
        """深度对话（kind=generate；参数嵌套透传，见 generate 注）"""
        ctx = context or {}
        return self.request("chat", message=message, context=ctx, kind="generate",
                            kwargs=dict(kwargs))

    def train_launch(self, task: dict, **kwargs) -> dict:
        """训练任务启动（kind=train；2026-08-23 实装 worker_launcher 异步 spawn）。

        task 契约（worker_launcher 侧消费）：
          {"script": 训练脚本绝对路径(必填), "args": [参数...](可选),
           "python": 子进程解释器(可选,默认当前 venv), "task_id": 可选}
        返回 {"status":"ok","task_id","pid","log_path"}；训练子进程独立运行，
        train_status 轮询进度/退出码。kwargs 走嵌套透传（M1 纪律）。
        """
        return self.request("train_launch", task=task, kind="train",
                            kwargs=dict(kwargs))

    def train_status(self, task_id: str, **kwargs) -> dict:
        """训练任务状态查询（kind=train；2026-08-23 实装）。

        返回 {"status","task_id","state":"running|finished|failed",
              "exit_code","elapsed_s","log_tail"}。
        """
        return self.request("train_status", task_id=task_id, kind="train",
                            kwargs=dict(kwargs))


# ── 全局单例（沿 TTS _worker_client 惯例） ─────────────────────────────
_worker_client: Optional[WorkerClient] = None
_worker_lock = threading.Lock()


def get_worker_client() -> WorkerClient:
    """获取全局 worker 代理（懒创建）"""
    global _worker_client
    with _worker_lock:
        if _worker_client is None:
            _worker_client = WorkerClient()
        return _worker_client