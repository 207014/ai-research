# -*- coding: utf-8 -*-
"""resource_arbiter.py — 统一资源账簿与仲裁器（阶段0-C，新建独立模块）

来源：
  - 施工方案_学习改造_v0.2 仲裁2（统一 worker 协议 + resource_arbiter）
  - 仲裁6（resources.yaml 单一账簿）/ 仲裁9（GPU 优先 fp32 / 8192MB / 串行 / 探测回切）
  - 调研_GPU算力实测 T9 §六 / §8.2（实测：并发≤3、单 worker CPU≤2 核、内存≤2048MB、
    单批≤1800s、语言训练≤20M token/50 epoch/8h、日配额视频120min/图片500/音频120min、
    队列≤200、显存预算 8192MB、GPU 串行、RT-Training GPU-only、背压 16ms×10 步）

职责：
  - 令牌池：acquire()/release()，并发计数 + 预算校验
  - check(resource) -> (granted, reason)：只校验不改状态
  - GPU 单任务互斥：acquire_gpu()/release_gpu()（第二个 acquire_gpu 拒绝）
  - gpu_probe()：结构化 DML 可用性探测（T9 要求，每 5 分钟重探；本模块提供探测骨架）

设计约束：
  - 独立实现，不 import 任何现有模块（避免循环依赖），可单文件运行 + 自测。
  - 红线：本文件为新增文件，不修改任何现有模块；不接 main.py。
  - 本机已确认 PyYAML 6.0.3 可用；yaml 缺失时退化为内置默认配置（模块永不因配置缺失而不可用）。

用法（后续 worker_launcher / self_directed_learning 接入点）：
    arb = ResourceArbiter()                        # 自动加载同目录 resources.yaml
    ok, tok = arb.acquire({'cpu_cores': 2, 'memory_mb': 512, 'gpu': False})
    if ok:
        try: ... 干活 ...
        finally: arb.release(tok)
    if arb.acquire_gpu():
        try: ... GPU 任务（串行，独占）...
        finally: arb.release_gpu()
"""

import os
import sys
import time
import threading
import subprocess
import logging
from collections import deque
from typing import Optional

try:
    import ctypes
    _HAS_CTYPES = True
except Exception:
    _HAS_CTYPES = False

logger = logging.getLogger("resource_arbiter")

# ── 内置默认显存动态分配配置（resources.yaml vram_dynamic 段兜底）────
DYNAMIC_VRAM_DEFAULTS = {
    "enabled": True,
    "strategy": "game_split",        # game_split: 游戏态对半 / full_idle: 空闲用满
    "game_reserve_mb": 8192,         # 游戏态：至少给系统 8GB（训练可用 = total - reserve）
    "idle_cap_mb": 15360,            # 空闲态：训练可用上限 15GB（16GB 留 1GB 底线）
    "idle_floor_mb": 1024,           # 空闲态：系统强制留 1GB
    "total_fallback_mb": 16337,      # 探测不到总显存时的已知值（RX 6800 XT 16GB）
    "probe_interval_s": 60,          # 前台/显存探测缓存间隔（低频，避免频繁 WMI/子进程）
    "fullscreen_detect": True,
    "cpu_only_on_fail": True,
    "game_wordlist": [               # 已知前台游戏名关键词（可配，命中→游戏态）
        "steam", "epic games", "valorant", "lol ", "league of legends", "cs2", "csgo",
        "apex", "elden ring", "gta", "voxelworld", "genshin", "游戏A", "游戏B",
        "warcraft", "overwatch", "pubg", "fortnite", "dota", "英雄联盟", "dota2",
        "cyberpunk", "red dead", "stardew", "terraria", "hades", "hollow knight",
    ],
}
DEFAULT_CONFIG = {
    "gpu": {
        "enabled": True,
        "primary": True,
        "vram_budget_mb": 8192,
        "backend": "dml",
        "fallback": "cpu",
        "probe_interval_s": 300,
        "venv_python": "C:/AI/DeepSeek harness/09_临时/dm_venv/Scripts/python.exe",
    },
    "workers": {
        "max_concurrent": 3,
        "gpu_tasks_serial": True,
        "cpu_cores_max": 2,
        "mem_mb_max": 2048,
        "batch_max_s": 1800,
    },
    "language": {"tokens_max": 20000000, "epochs_max": 50, "train_hours_max": 8},
    "quotas": {"video_min_d": 120, "image_max": 500, "audio_min_d": 120},
    "queue": {"max_items": 200},
    "realtime_training": {
        "gpu_only": True,
        "backpressure": {"step_ms": 16, "pause_after_steps": 10},
    },
}


class ResourceArbiter:
    """统一资源账簿与仲裁器：令牌池 + 并发计数 + 预算校验 + GPU 串行互斥 + 探测。"""

    def __init__(self, config_path=None, config=None):
        """
        Args:
            config_path: resources.yaml 路径（None = 默认加载本文件同目录 resources.yaml）
            config: 直接注入配置 dict（优先级最高，测试用）；None 则从文件加载。
        """
        self.config = None
        self.config_path = config_path
        self._load_config(config)
        self._init_vram_dynamic()

        # ── 全局计数器（并发槽位状态） ──
        self._lock = threading.Lock()          # 保护下述状态
        self._cond = threading.Condition(self._lock)
        self._active = 0                       # 当前并发占用数
        self._tokens = {}                      # token_id -> {resource, ts}
        self._token_seq = 0
        self._last_token = None                # t31 兼容别名：最近领取的 token（release_token 无参时释放）

        # ── GPU 互斥状态（单卡串行） ──
        self._gpu_lock = threading.Lock()      # 互斥锁：acquire_gpu 即非阻塞抢锁
        self._gpu_holder = None                # 持有 GPU 的 token_id

        # ── 统计计数器 ──
        self.total_acquires = 0
        self.total_releases = 0
        self.total_rejects = 0
        self.gpu_acquires = 0
        self.gpu_releases = 0
        self.probe_count = 0
        self.last_probe = None

        # ── 背压状态（L3，RT-Training） ──
        self.backpressure_active = False       # 主循环超预算时暂停新任务
        self.backpressure_since = 0.0

        # ── 显存动态分配状态（P1） ──
        self._plan_lock = threading.Lock()
        self._gpu_plan_cache: Optional[dict] = None
        self._plan_cache_ts = 0.0
        self._gpu_effective_enabled = True     # 动态层有效 GPU 可用性（false → cpu_only 回退）
        self._dynamic_vram_mb = 0              # 当前动态训练可用显存预算
        self._vram_mode = "unknown"            # game | idle | cpu_only
        self._foreground_override = None       # 测试注入：强制前台游戏态 True/False/None(=自动)
        self._probe_override = None            # 测试注入：强制显存探测结果 dict

    # ── 显存动态分配：配置段并入（resources.yaml 可覆写） ─────────────
    def _init_vram_dynamic(self):
        if "vram_dynamic" not in self.config:
            self.config["vram_dynamic"] = {}
        self.config["vram_dynamic"] = self._merge(DYNAMIC_VRAM_DEFAULTS,
                                                  self.config.get("vram_dynamic", {}))

    # =================================================================
    # 配置
    # =================================================================

    def _load_config(self, injected):
        """加载配置：注入 dict > yaml 文件 > 内置默认。永不抛异常。"""
        if injected is not None:
            self.config = self._merge(DEFAULT_CONFIG, injected)
            return
        self.config = dict(DEFAULT_CONFIG)     # 先深拷贝一层兜底
        if self.config_path is None:
            self.config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            "resources.yaml")
        if not os.path.exists(self.config_path):
            logger.warning("[resource_arbiter] 配置缺失 %s，使用内置默认", self.config_path)
            return
        try:
            import yaml
            with open(self.config_path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f) or {}
            self.config = self._merge(DEFAULT_CONFIG, loaded)
            logger.info("[resource_arbiter] 配置加载 %s", self.config_path)
        except Exception as e:
            logger.warning("[resource_arbiter] 配置解析失败(%s)，使用内置默认", e)

    @staticmethod
    def _merge(base, over):
        """浅层合并（dict 递归一层）：over 覆盖 base。"""
        out = dict(base)
        for k, v in (over or {}).items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = {**out[k], **v}
            else:
                out[k] = v
        return out

    # =================================================================
    # 预算校验（不改状态）
    # =================================================================

    def check(self, resource):
        """
        预算校验：请求资源是否符合全局预算。
        resource 支持字段：cpu_cores / memory_mb / gpu(bool) / batch_duration_s
        Returns:
            (granted: bool, reason: str)  — granted=True 表示预算允许；
            注意：不检查并发槽位（槽位由 acquire 负责）。
        """
        resource = resource or {}
        g = self.config["gpu"]
        w = self.config["workers"]

        if not g.get("enabled", True) and resource.get("gpu"):
            return False, "gpu_disabled"
        if resource.get("gpu") and not g.get("primary", True):
            # 非 GPU-first 模式下 GPU 任务仍允许（兜底模式），不拒绝；仅记录
            pass
        cpu = resource.get("cpu_cores", 1)
        if cpu > w.get("cpu_cores_max", 2):
            return False, "cpu_over_budget"
        mem = resource.get("memory_mb", 0)
        if mem > w.get("mem_mb_max", 2048):
            return False, "mem_over_budget"
        dur = resource.get("batch_duration_s", 0)
        if dur > w.get("batch_max_s", 1800):
            return False, "batch_over_budget"
        if resource.get("gpu"):
            req_vram = int(resource.get("vram_mb", 0) or 0)
            if req_vram and req_vram > self.vram_budget_mb():
                return False, "vram_over_budget"
            if resource.get("gpu") and self._gpu_busy() and not resource.get("gpu_wait_ok"):
                # GPU 预算层面：GPU 任务串行，若当前已被占用则未获准
                # （acquire_gpu 才是最终互斥入口；此处给调用方提前信号）
                return False, "gpu_busy"
        return True, "ok"

    def _gpu_busy(self):
        return self._gpu_holder is not None or self._gpu_lock.locked()

    # =================================================================
    # 令牌池：acquire / release
    # =================================================================

    def acquire(self, resource=None, blocking=False, timeout_s=None):
        """
        获取资源令牌（预算校验 + 并发槽位）。
        Args:
            resource: 请求资源 dict（cpu_cores/memory_mb/gpu/batch_duration_s）
            blocking: True = 并发满时等待槽位（最多 timeout_s 秒）；False = 立即拒绝
            timeout_s: blocking 模式下的最长等待秒数
        Returns:
            成功: (True, token_dict)；失败: (False, None)；last_reason 记录原因。
        """
        resource = resource or {}
        granted, reason = self.check(resource)
        if not granted:
            with self._lock:
                self.total_rejects += 1
            self.last_reason = reason
            return False, None
        if self._is_backpressured() and resource.get("gpu"):
            # 背压活跃时不接受新的 GPU 实时任务（RT-Training L3）
            with self._lock:
                self.total_rejects += 1
            self.last_reason = "backpressure_active"
            return False, None

        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._cond:
            while self._active >= self.config["workers"]["max_concurrent"]:
                if not blocking:
                    self.total_rejects += 1
                    self.last_reason = "concurrency_full"
                    return False, None
                remaining = 0.0 if deadline is None else deadline - time.monotonic()
                if deadline is not None and remaining <= 0:
                    self.total_rejects += 1
                    self.last_reason = "concurrency_full_timeout"
                    return False, None
                self._cond.wait(timeout=remaining if deadline is not None else 0.5)

            self._active += 1
            self._token_seq += 1
            token = {
                "id": self._token_seq,
                "resource": dict(resource),
                "ts": time.time(),
            }
            self._tokens[token["id"]] = token
            self.total_acquires += 1
            self.last_reason = "ok"
            return True, token

    def release(self, token=None):
        """
        释放令牌。token 可省略（资源 dict 不带 GPU 的令牌可以按任意顺序释放：
        令牌池只计数；若该令牌持有 GPU 则由 acquire_gpu 的互斥锁保障正确性）。
        """
        with self._cond:
            if self._active <= 0:
                self.last_reason = "nothing_to_release"
                return False
            self._active -= 1
            self.total_releases += 1
            tid = token.get("id") if isinstance(token, dict) else None
            if tid is not None and tid in self._tokens:
                del self._tokens[tid]
            self._cond.notify_all()
            return True

    # =================================================================
    # 兼容别名：acquire_token / release_token（t31 令牌契约修复 2026-08-23）
    # worker_client.request 契约（main.py L1122 注明"request 内已挂钩 acquire_token/release_token"）
    # 此前方法不存在 → 每次 request 抛 AttributeError → LM chat 每次走模板兜底（功能退化，t31 坐实）。
    # 语义对齐 acquire/release：
    #   - acquire_token(kind=...)：kind → resource dict（feature 档 = 1 核/512MB，resources.yaml
    #     单 worker 预算口径）；成功返回 token dict，失败 None；token 留存 _last_token。
    #   - release_token(token=None)：无参时释放最近领取的 token（防 _tokens 表只增不清）。
    # =================================================================
    def acquire_token(self, kind: str = "feature", resource=None,
                      blocking: bool = False, timeout_s=None) -> Optional[dict]:
        """令牌领取别名：kind 映射资源档位 → acquire(...)。

        Returns: 成功 = token dict（供调用方持有）；失败 = None。
        """
        res = dict(resource) if resource else {}
        res.setdefault("kind", kind)
        res.setdefault("cpu_cores", 1)
        res.setdefault("memory_mb", 512)
        ok, token = self.acquire(res, blocking=blocking, timeout_s=timeout_s)
        if ok:
            self._last_token = token
        return token if ok else None

    def release_token(self, token=None) -> bool:
        """令牌释放别名：无参时释放最近领取的 token（_last_token）。"""
        t = token if token is not None else getattr(self, "_last_token", None)
        return self.release(t)

    # =================================================================
    # GPU 单任务互斥（串行）
    # =================================================================

    def acquire_gpu(self, blocking=False, timeout_s=None, token=None, vram_mb=None):
        """
        GPU 互斥获取：同一时刻至多 1 个 GPU 任务（单卡串行）。
        Args:
            blocking: True 则等待当前 GPU 任务释放（最多 timeout_s）；False 立即尝试
            timeout_s: blocking 最长等待
            vram_mb: 本任务预估显存占用；超过当前动态预算则拒绝（vram_over_budget）
        Returns:
            True 成功 / False 失败（last_reason: gpu_busy / gpu_disabled / gpu_unavailable_cpu_only / vram_over_budget）。
        """
        g = self.config["gpu"]
        if not g.get("enabled", True):
            self.last_reason = "gpu_disabled"
            return False
        if not self._gpu_effective_enabled:
            self.last_reason = "gpu_unavailable_cpu_only"
            return False
        if vram_mb:
            if int(vram_mb) > self.vram_budget_mb():
                self.last_reason = "vram_over_budget"
                return False
        got = self._gpu_lock.acquire(blocking=blocking,
                                     timeout=timeout_s if blocking else -1)
        if not got:
            self.last_reason = "gpu_busy"
            return False
        self._gpu_holder = token.get("id") if isinstance(token, dict) else None
        self.gpu_acquires += 1
        self.last_reason = "ok"
        return True

    def release_gpu(self):
        """释放 GPU 互斥（必须由 acquire_gpu 成功者调用）。"""
        try:
            self._gpu_lock.release()
            self._gpu_holder = None
            self.gpu_releases += 1
            self.last_reason = "ok"
            return True
        except RuntimeError:
            self.last_reason = "gpu_not_held"
            return False

    # =================================================================
    # 背压（L3，RT-Training）
    # =================================================================

    def report_main_loop_latency(self, step_ms):
        """
        主循环健康探针：step 延迟超过阈值连续 pause_after_steps 步 → 激活背压。
        调用方（阶段1 主循环接入）每步调用一次。
        """
        cfg = self.config["realtime_training"]["backpressure"]
        if step_ms > cfg.get("step_ms", 16):
            self._backpressure_streak = getattr(self, "_backpressure_streak", 0) + 1
            if self._backpressure_streak >= cfg.get("pause_after_steps", 10):
                if not self.backpressure_active:
                    self.backpressure_active = True
                    self.backpressure_since = time.time()
                    logger.warning("[resource_arbiter] 主循环超预算 %s 步 → 背压激活",
                                   self._backpressure_streak)
        else:
            self._backpressure_streak = 0
            if self.backpressure_active:
                self.backpressure_active = False
                logger.info("[resource_arbiter] 主循环恢复 → 背压解除")

    def _is_backpressured(self):
        return self.backpressure_active

    # =================================================================
    # P1 显存动态分配（游戏对半 / 空闲用满；GPU 不可用→cpu_only）
    # =================================================================

    def _foreground_title(self) -> str:
        """前台窗口标题（Windows；失败/非 Windows 返回空串）。"""
        if not _HAS_CTYPES:
            return ""
        try:
            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            if not hwnd:
                return ""
            buf = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(hwnd, buf, 512)
            return buf.value
        except Exception:
            return ""

    def _window_is_fullscreen(self) -> bool:
        """前台窗口矩形≈主屏 → 全屏启发式（无边框/独占）。"""
        if not _HAS_CTYPES:
            return False
        try:
            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            if not hwnd:
                return False
            rect = ctypes.wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            smx = user32.GetSystemMetrics(0)   # SM_CXSCREEN
            smy = user32.GetSystemMetrics(1)
            return (rect.right - rect.left) >= (smx - 2) \
                and (rect.bottom - rect.top) >= (smy - 2)
        except Exception:
            return False

    def _foreground_is_game(self) -> bool:
        """前台是否为游戏态：窗口标题命中游戏词表 或 全屏。未知→False(空闲)。测试可注入。"""
        if self._foreground_override is not None:
            return bool(self._foreground_override)
        dyn = self.config["vram_dynamic"]
        title = self._foreground_title().lower()
        for kw in dyn.get("game_wordlist", []):
            if kw.lower() in title:
                return True
        if dyn.get("fullscreen_detect", True) and self._window_is_fullscreen():
            return True
        return False

    def _probe_vram_mb(self, timeout_s=15) -> dict:
        """查询 GPU 总显存/空闲显存（尽力）。本模块自身不 import torch（铁律）：
        CUDA 经系统 python 子进程读 mem_get_info；DML/本机无 CUDA → 用已知 fallback。
        Returns {available, total_mb, free_mb, method, reason, probed_at}
        """
        if self._probe_override is not None:
            return dict(self._probe_override)
        dyn = self.config["vram_dynamic"]
        base = {"available": False, "total_mb": 0, "free_mb": 0,
                "method": "none", "reason": "", "probed_at": time.time()}
        probe = self.gpu_probe(timeout_s=timeout_s)
        if not probe.get("available"):
            base.update({"reason": probe.get("reason", "gpu_unavailable"),
                         "method": "gpu_probe"})
            return base
        total_mb = int(dyn.get("total_fallback_mb", 16337))
        free_mb = None
        method = "config_fallback"
        try:
            import re as _re
            out = subprocess.run(
                [sys.executable, "-c",
                 "import torch; print('CUDA', torch.cuda.is_available(), "
                 "torch.cuda.mem_get_info() if torch.cuda.is_available() else (0,0))"],
                capture_output=True, text=True, timeout=timeout_s)
            txt = (out.stdout or "")
            if "CUDA True" in txt:
                m = _re.search(r"\(([0-9]+),\s*([0-9]+)\)", txt)
                if m:
                    free_mb, total_mb = int(m.group(1)) // 1048576, int(m.group(2)) // 1048576
                    method = "cuda_mem_get_info(subproc)"
        except Exception:
            pass
        base.update({"available": True, "total_mb": total_mb,
                     "free_mb": free_mb if free_mb is not None else total_mb,
                     "method": method, "reason": "ok"})
        return base

    def compute_dynamic_budget(self, force: bool = False) -> dict:
        """
        计算当前动态显存预算（带缓存）。
        策略（用户诉求）：
          - 前台为游戏 → budget = total - game_reserve（对半，如 16GB→8GB 各一半）
          - 空闲      → budget = min(idle_cap, total - idle_floor)（16GB→15GB 用满，留 1GB 底线）
          - 无 GPU / 查询失败 → cpu_only（budget=0，gpu_effective_enabled=False）
        """
        now = time.time()
        dyn = self.config["vram_dynamic"]
        with self._plan_lock:
            if self._gpu_plan_cache and not force \
                    and now - self._plan_cache_ts < float(dyn.get("probe_interval_s", 60)):
                return dict(self._gpu_plan_cache)

        plan = {"mode": "cpu_only", "total_mb": 0, "budget_mb": 0, "free_mb": 0,
                "is_game": False, "method": "none", "reason": "", "ts": now,
                "gpu_enabled": True}
        probe = self._probe_vram_mb()
        if not probe.get("available"):
            plan.update({"reason": probe.get("reason", "gpu_unavailable"),
                         "method": probe.get("method", "none"), "gpu_enabled": False})
            self._apply_plan(plan)
            return plan

        is_game = self._foreground_is_game()
        total = int(probe.get("total_mb", dyn.get("total_fallback_mb", 16337)))
        free = int(probe.get("free_mb", total))
        if is_game:
            budget = max(0, total - int(dyn.get("game_reserve_mb", 8192)))
            plan.update({
                "mode": "cpu_only" if budget == 0 else "game",
                "budget_mb": budget,
                "reason": f"游戏态：total-{int(dyn.get('game_reserve_mb', 8192))}MB={budget}MB（对半）",
            })
        else:
            budget = min(int(dyn.get("idle_cap_mb", 15360)),
                         max(0, total - int(dyn.get("idle_floor_mb", 1024))))
            plan.update({
                "mode": "idle", "budget_mb": budget,
                "reason": f"空闲态：min(idle_cap,total-floor)={budget}MB（用满）",
            })
        plan.update({"total_mb": total, "free_mb": free, "is_game": is_game,
                     "method": probe.get("method", "none"), "gpu_enabled": True})
        self._apply_plan(plan)
        return plan

    def _apply_plan(self, plan: dict):
        with self._plan_lock:
            self._gpu_effective_enabled = plan.get("gpu_enabled", True) and plan.get("mode") != "cpu_only"
            self._dynamic_vram_mb = int(plan.get("budget_mb", 0))
            self._vram_mode = plan.get("mode", "unknown")
            self._gpu_plan_cache = plan
            self._plan_cache_ts = time.time()

    def get_gpu_plan(self, force: bool = False) -> dict:
        """返回动态显存计划（mode/total/budget/free/is_game/method/reason）。"""
        return self.compute_dynamic_budget(force=force)

    def vram_budget_mb(self) -> int:
        """当前动态训练可用显存预算（MB；cpu_only 为 0）。"""
        return self._dynamic_vram_mb

    def is_effective_cpu_only(self) -> bool:
        """动态层是否已回退 cpu_only（GPU 不可用/预算 0）。"""
        return not self._gpu_effective_enabled

    # =================================================================
    # GPU 探测（T9 要求：每 5 分钟重探；先实现探测函数骨架）
    # =================================================================

    def gpu_probe(self, timeout_s=20):
        """
        结构化 DML 可用性探测。
        流程：定位 dm_venv python → 子进程 import torch_directml/torch → 报告可用/fallback+原因。
        Returns:
            {
              "available": bool,
              "backend": "dml"|"cpu",
              "reason": str,
              "probed_at": float,
              "venv_python": str|None,
              "device_name": str|None,
              "detail": {...}
            }
        """
        self.probe_count += 1
        probed_at = time.time()
        venv = self.config["gpu"].get("venv_python")
        result = {
            "available": False,
            "backend": "cpu",
            "reason": "not_probed",
            "probed_at": probed_at,
            "venv_python": venv,
            "device_name": None,
            "detail": {"sys_torch": False, "sys_torch_directml": False},
        }

        # 1) 定位 dm_venv python
        if not venv or not os.path.exists(venv):
            result["reason"] = "dm_venv_not_found"
            self.last_probe = result
            return result

        # 2) 系统环境 torch 快照（区分"环境缺 vs DML 缺"）
        try:
            import torch
            result["detail"]["sys_torch"] = True
        except Exception:
            pass
        try:
            import torch_directml
            result["detail"]["sys_torch_directml"] = True
        except Exception:
            pass

        # 3) dm_venv 子进程探测（骨架：DML 可用 → available；失败 → fallback + 原因）
        probe_code = (
            "import sys\n"
            "try:\n"
            "    import torch_directml as tdml, torch\n"
            "    dev = tdml.device()\n"
            "    print('DML_OK', str(dev))\n"
            "except Exception as e:\n"
            "    print('DML_FAIL', type(e).__name__, str(e)[:200])\n"
        )
        try:
            proc = subprocess.run(
                [venv, "-c", probe_code],
                capture_output=True, text=True, timeout=timeout_s,
            )
            out = (proc.stdout or "").strip().splitlines()
            line = out[0] if out else ""
            if line.startswith("DML_OK"):
                result["available"] = True
                result["backend"] = "dml"
                result["reason"] = "ok"
                result["device_name"] = line[len("DML_OK"):].strip() or None
            else:
                result["reason"] = "dml_import_failed:" + line if line else "dml_probe_empty"
        except subprocess.TimeoutExpired:
            result["reason"] = "dm_venv_probe_timeout"
        except Exception as e:
            result["reason"] = "probe_exec_error:" + type(e).__name__

        result["detail"]["probe_rc"] = proc.returncode if "proc" in dir() else None
        self.last_probe = result
        return result

    # =================================================================
    # 统计
    # =================================================================

    def get_stats(self):
        """全局计数器快照。"""
        return {
            "active": self._active,
            "token_count": len(self._tokens),
            "total_acquires": self.total_acquires,
            "total_releases": self.total_releases,
            "total_rejects": self.total_rejects,
            "gpu_acquires": self.gpu_acquires,
            "gpu_releases": self.gpu_releases,
            "gpu_busy": self._gpu_busy(),
            "probe_count": self.probe_count,
            "backpressure_active": self.backpressure_active,
            "vram_mode": self._vram_mode,
            "dynamic_vram_mb": self._dynamic_vram_mb,
            "gpu_effective_enabled": self._gpu_effective_enabled,
            "config_path": self.config_path,
            "config": {
                "gpu_enabled": self.config["gpu"].get("enabled"),
                "max_concurrent": self.config["workers"].get("max_concurrent"),
                "cpu_cores_max": self.config["workers"].get("cpu_cores_max"),
                "mem_mb_max": self.config["workers"].get("mem_mb_max"),
                "vram_budget_mb": self.config["gpu"].get("vram_budget_mb"),
            },
        }


# =====================================================================
# 自测
# =====================================================================

def _test():
    """自测入口（不依赖外部文件/真实 GPU；配置用内置默认）。"""
    print("\n[TEST] resource_arbiter — 资源账簿与仲裁器自测")

    failures = []
    def t(name, cond, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} "
              + (f"-- {detail}" if detail and not cond else ""))
        if not cond:
            failures.append(name)

    arb = ResourceArbiter(config=dict(DEFAULT_CONFIG))

    # T1: 预算校验
    t("预算: cpu_cores<=2 通过", arb.check({"cpu_cores": 2})[0],
      str(arb.check({"cpu_cores": 2})))
    t("预算: cpu_cores=4 拒绝", arb.check({"cpu_cores": 4}) == (False, "cpu_over_budget"),
      str(arb.check({"cpu_cores": 4})))
    t("预算: memory 2048 通过", arb.check({"memory_mb": 2048})[0])
    t("预算: memory 4096 拒绝", arb.check({"memory_mb": 4096}) == (False, "mem_over_budget"),
      str(arb.check({"memory_mb": 4096})))
    t("预算: batch 1800 通过", arb.check({"batch_duration_s": 1800})[0])
    t("预算: batch 3600 拒绝", arb.check({"batch_duration_s": 3600}) == (False, "batch_over_budget"),
      str(arb.check({"batch_duration_s": 3600})))

    # T2: 并发 3 满 → 第 4 个拒绝 → release 恢复
    toks = []
    for i in range(3):
        ok, tok = arb.acquire({"cpu_cores": 2, "memory_mb": 512})
        t(f"并发 [{i+1}/3] 获取成功", ok, arb.last_reason)
        if ok:
            toks.append(tok)
    ok4, _t4 = arb.acquire({"cpu_cores": 1})
    t("并发满 → 第 4 个拒绝", (not ok4) and arb.last_reason == "concurrency_full",
      f"ok4={ok4} reason={arb.last_reason}")
    ok_rel = arb.release(toks[0])
    t("release 成功", ok_rel)
    ok5, t5 = arb.acquire({"cpu_cores": 1})
    t("release 后恢复可获取", ok5, f"reason={arb.last_reason}")

    # T3: GPU 互斥（串行）
    g1 = arb.acquire_gpu()
    t("GPU 第一次获取成功", g1, arb.last_reason)
    g2 = arb.acquire_gpu()
    t("GPU 第二次拒绝(gpu_busy)", (not g2) and arb.last_reason == "gpu_busy",
      f"g2={g2} reason={arb.last_reason}")
    t("release_gpu 成功", arb.release_gpu())
    g3 = arb.acquire_gpu()
    t("GPU 释放后恢复", g3, f"reason={arb.last_reason}")
    arb.release_gpu()

    # T4: 全局计数器
    st = arb.get_stats()
    t("统计: total_acquires>=4", st["total_acquires"] >= 4, str(st["total_acquires"]))
    t("统计: total_rejects>=1", st["total_rejects"] >= 1, str(st["total_rejects"]))
    t("统计: gpu_acquires>=2", st["gpu_acquires"] >= 2, str(st["gpu_acquires"]))

    # T5: 显存动态分配（P1，模拟场景）
    print("\n  --- T5: 显存动态分配（模拟游戏/空闲/无GPU） ---")
    a = ResourceArbiter(config=dict(DEFAULT_CONFIG))
    a._probe_override = {"available": True, "total_mb": 16337, "free_mb": 12000,
                         "method": "fallback", "reason": "ok"}
    a._foreground_override = False                      # 空闲态
    plan_i = a.compute_dynamic_budget(force=True)
    t("空闲态: 用满≈15GB", plan_i["mode"] == "idle" and 15000 <= plan_i["budget_mb"] <= 15360,
      str(plan_i))
    a._foreground_override = True                       # 游戏态
    plan_g = a.compute_dynamic_budget(force=True)
    t("游戏态: 对半 8GB", plan_g["mode"] == "game" and plan_g["budget_mb"] == 16337 - 8192,
      str(plan_g))
    t("游戏态: 请求 5GB<8GB → 获准", a.acquire_gpu(vram_mb=5000), a.last_reason)
    a.release_gpu()
    t("游戏态: 请求 10GB>8GB → 拒 vram_over_budget",
      (not a.acquire_gpu(vram_mb=10000)) and a.last_reason == "vram_over_budget",
      a.last_reason)
    a._foreground_override = False
    plan_i2 = a.compute_dynamic_budget(force=True)
    t("空闲态: 请求 12GB<15GB → 获准", a.acquire_gpu(vram_mb=12288), a.last_reason)
    a.release_gpu()
    # check() 显存门
    a._foreground_override = True
    a.compute_dynamic_budget(force=True)
    t("check: gpu+16GB 超预算拒", a.check({"gpu": True, "vram_mb": 16384}) == (False, "vram_over_budget"),
      str(a.check({"gpu": True, "vram_mb": 16384})))
    # 无 GPU → cpu_only
    b = ResourceArbiter(config=dict(DEFAULT_CONFIG))
    b._probe_override = {"available": False, "total_mb": 0, "free_mb": 0,
                         "reason": "gpu_unavailable", "method": "gpu_probe"}
    plan_none = b.compute_dynamic_budget(force=True)
    t("无GPU: cpu_only 预算0", plan_none["mode"] == "cpu_only" and b.vram_budget_mb() == 0
      and b.is_effective_cpu_only(), str(plan_none))
    t("无GPU: acquire_gpu 拒", (not b.acquire_gpu()) and b.last_reason == "gpu_unavailable_cpu_only",
      b.last_reason)

    print(f"\n  summary: {len(failures)} failed")
    return failures


if __name__ == "__main__":
    f = _test()
    if f:
        print("FAILED:", f)
        sys.exit(1)
    print("ALL PASS")