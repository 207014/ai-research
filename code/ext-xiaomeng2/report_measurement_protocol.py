# -*- coding: utf-8 -*-
"""测量协议 v1 的**唯一实现**（尺子）：只读、自带身份、按协议输出一份 JSON。

协议正文：``docs/architecture/测量协议-v1.md``（本文件是它的可执行形式；两者口径必须
逐字一致，任何口径改动都必须同时改协议版本号与本文的 ``PROTOCOL_VERSION``）。

**为什么需要它**（七条教训，全部有真机证据，逐条落成字段/断言）：

1. **分析单元 = 题目内容身份**，不是含扫描序号的 ``chain_id``/``problem_id``。
   链式 = ``(首句, A, op, c)``；单步 = ``(语句, 规范答案)``。报出判定事件数 /
   不同题目数 / 重复倍数直方图 / 按题首次尝试率 / 按题任一尝试率 / 按次产出率 /
   良构产出率 / 良构条件下正确率；自洽断言 ``Σ_题 重复次数 == 判定事件数``。
2. **零假设在同侧、同批被判定题目上复算**，取"恒定发最高频符号"与"按产出边际独立
   抽样"两条基线中的**较大者**；任何"高于乱猜"的声明必须超过它，并给按题聚类的置换 p。
3. **"产出是否依赖输入"是一等判据**：同一道题多次呈现时，"她重复同一符号"的实测频率
   vs "按自己的产出边际独立抽样"的期望（置换检验）；配**阳性对照**（照抄策略 /
   目标答案可读化），对照不亮 ⇒ 报告自己判自己无效。
4. **判失（stall / after-unavailable）归侧**（用运行边界/换源时间戳），每个率旁边并列
   报出该侧判失占比；禁止在静默丢掉 20%+ 事件的总体上报侧别数字。
5. **时间一律用 wall time**；``monotonic_ns`` 跨段不可比。断言：时间戳单调；
   单个"周期"不得超过声明节奏的 10 倍，否则**拒绝给出周期结论**而不是照算。
6. **产物自带身份**：``script_sha256``、argv、steps/window/advance/cadence、``data_root``、
   ``wall_start/end``、``read_only: true``、协议版本号；如实报告脚本的 git 跟踪状态。
7. **判据只能有一套**："判定率"的三种分母**强制并列**；判据与基线由材料的答案边际
   **当场复算**得到，不许硬编码（脚本里没有任何 1/10 或 1/11 常量）。

**它只读**：只打开 ``<root>/events/*.json`` 与（可选）语料文本；不写任何数据根、不改任何
状态、不构造运行时、不启动主体。唯一可能的写动作是调用方显式给出的 ``--out``，
而 ``--out`` 落在任何数据根之内时本脚本**拒绝写**。

用法::

    python scripts/report_measurement_protocol.py \\
        --root flat-chain=data/flat-chain-2 \\
        --corpus flat-chain=corpora/数学练习-两步链-拉平 \\
        --cadence-seconds 0.8 --steps 320 \\
        --window-codepoints 256 --advance-codepoints 16
"""
from __future__ import annotations

import argparse
import bisect
import collections
import dataclasses
import glob
import hashlib
import itertools
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from statistics import NormalDist
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from xiaomeng.environments.text.chain_task import (  # noqa: E402
    ChainTaskScanner,
    resolve_chain_declaration,
)
from xiaomeng.environments.text.math_verifier import (  # noqa: E402
    MathIndependentVerifier,
)

PROTOCOL_VERSION = "measurement-protocol-v1"
SCHEMA = "measurement-protocol-report-v1"
SCRIPT = "scripts/report_measurement_protocol.py"

VERIFIER_SOURCE = "production_independent_verifier"
ACTION_SOURCE = "production_action"
RUN_START_SOURCE = "production_run_start"
RUN_END_SOURCE = "production_run_end"

DEFAULT_SEED = 20260921
DEFAULT_PERMUTATIONS = 2000
DEFAULT_BOOTSTRAP = 2000
DEFAULT_ALPHA = 0.05
DEFAULT_POWER = 0.80
CYCLE_LIMIT_MULTIPLE = 10.0
DIGITS = frozenset("0123456789")
_NORMAL = NormalDist()

CHAIN_CONTENT_ID_UNIT = "(首句, A, op, c)"
SINGLE_CONTENT_ID_UNIT = "(语句, 规范答案)"

# 三种分母的**声明名称**（"判定率"一词在本协议里只能通过这三个名字使用）。
DENOMINATOR_ALL_EVENTS = "all_verifier_events"
DENOMINATOR_JUDGED_PRODUCTIONS = "judged_productions"
DENOMINATOR_DISTINCT_PROBLEMS = "distinct_problems"

STALL_REASON_CODES = ("stalled-window", "after-observation-unavailable")


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_tracking(path: Path) -> dict[str, Any]:
    """如实报告脚本在 git 里的跟踪状态（只读；绝不 add/commit）。"""
    try:
        relative = str(path.resolve().relative_to(_REPO_ROOT.resolve()))
    except ValueError:
        return {"tracked": None, "reason": "脚本不在仓库根之内，无法判跟踪状态"}
    try:
        listed = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", relative],
            cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=30)
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", relative],
            cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as error:  # pragma: no cover
        return {"tracked": None, "reason": f"git 不可用或超时: {error}"}
    tracked = listed.returncode == 0
    porcelain = status.stdout.strip()
    return {
        "tracked": tracked,
        "git_status_porcelain": porcelain,
        "state": ("tracked-clean" if tracked and not porcelain
                  else ("tracked-modified" if tracked else "untracked")),
        "declaration": "本协议不许 commit；这里只报告事实，不把入库与否当成证据强度",
    }


def _percentile(sorted_values: Sequence[float], quantile: float) -> float | None:
    """线性插值分位数（声明式；不引入 numpy 依赖）。"""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = quantile * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return float(sorted_values[lower] * (1.0 - fraction)
                 + sorted_values[upper] * fraction)


def _entropy(counts: collections.Counter) -> float:
    total = sum(counts.values())
    if not total:
        return 0.0
    return -sum((n / total) * math.log2(n / total) for n in counts.values())


def _reason_code(reason: str) -> str:
    """判定理由 → 稳定理由码（环境自己的理由文本，逐字复算，不猜）。"""
    text = reason or ""
    if "the after frame is not strictly newer than the production" in text:
        return "stalled-window"
    if "after observation unavailable" in text:
        return "after-observation-unavailable"
    if "no complete statement from the raw stream was current" in text:
        return "produced-into-void"
    if "equal the two independently computed results" in text:
        return "chain-verified"
    if "has not been written yet" in text:
        return "chain-first-ok-second-not-written"
    if "diverge from the independently computed first result" in text:
        return "chain-first-step-wrong"
    if "diverges from the independently computed second result" in text:
        return "chain-second-step-wrong"
    if text == "diverged":
        return "diverged"
    if "equal the independently computed" in text:
        return "single-answer-correct"
    if "diverge from the independently computed" in text:
        return "single-answer-wrong"
    if "strict prefix of the independently computed" in text:
        return "single-answer-prefix"
    if "ENVIRONMENT_NO_EFFECT" in text:
        return "environment-no-effect"
    if "pixel change observed" in text:
        return "pixel-change-other-environment"
    return "other:" + text[:48]


def _well_formed(produced: str, expected_symbols: int | None) -> tuple[bool, bool]:
    """（良构, 长度完整）：良构 = 非空、全 ASCII 数字、规范十进制写法（无前导零）。"""
    if not produced or any(character not in DIGITS for character in produced):
        return False, False
    if not (produced == "0" or not produced.startswith("0")):
        return False, False
    return True, (expected_symbols is None or len(produced) == expected_symbols)


class _Categorical:
    """确定性分类抽样（固定 seed 同结果；比 random.choices 快一个量级）。"""

    def __init__(self, symbols: Sequence[str], weights: Sequence[float]) -> None:
        self.symbols = list(symbols)
        running = list(itertools.accumulate(weights))
        total = running[-1]
        self.cumulative = [value / total for value in running]

    def draw(self, source: random.Random) -> str:
        return self.symbols[bisect.bisect_left(self.cumulative, source.random())]


def _marginal(counts: collections.Counter) -> dict[str, float]:
    total = sum(counts.values())
    if not total:
        return {}
    return {key: value / total for key, value in counts.items()}


def _grouped(values: Sequence[Any], groups: Sequence[Any]
             ) -> "collections.OrderedDict[Any, list[Any]]":
    grouped: "collections.OrderedDict[Any, list[Any]]" = collections.OrderedDict()
    for value, group in zip(values, groups):
        grouped.setdefault(group, []).append(value)
    return grouped


# ---------------------------------------------------------------------------
# 事件读取（只读）
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class RawEvent:
    event_id: str
    wall_ns: int
    mono_ns: int
    source: str
    payload: dict


@dataclasses.dataclass
class JudgedEvent:
    """一次判定事件（协议分析单元的原料；身份与统计都长在它上面）。"""

    index: int
    event_id: str
    wall_ns: int
    mono_ns: int
    run_id: str | None
    side: str
    family: str                      # "chain" | "single" | "other"
    status: str
    reason_code: str
    statement: str | None
    answer: str | None               # 单步 = 规范答案；链式 = 第一步规范答案
    second_answer: str | None
    content_id: str | None           # 题目内容身份（协议第 1 条）
    produced: str
    produced_symbol: str             # 产出的第一个符号（空产出 = ""）
    well_formed: bool
    complete_length: bool
    correct: bool                    # 单步 = VERIFIED；链式 = step1 VERIFIED
    whole_correct: bool              # 链式 = 整链 VERIFIED；单步 = VERIFIED


def _side_from_source(path: str) -> str:
    """侧 = 源文件名词干（train / heldout / 真实教材文件名……）。"""
    if not path:
        return "unattributed"
    return Path(path).stem.lower() or "unattributed"


def load_root(root: Path) -> dict[str, Any]:
    """读取一个数据根的 events/*.json（只读），返回原始事件与运行边界。"""
    events: list[RawEvent] = []
    for path in sorted(glob.glob(str(root / "events" / "*.json"))):
        try:
            document = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        source = str(document.get("source") or "")
        payload = document.get("payload") or {}
        events.append(RawEvent(
            event_id=str(document.get("event_id") or Path(path).stem),
            wall_ns=int(document.get("wall_time_ns") or 0),
            mono_ns=int(document.get("monotonic_ns") or 0),
            source=source,
            payload=payload if isinstance(payload, dict) else {}))
    events.sort(key=lambda event: (event.wall_ns, event.event_id))

    runs: list[dict[str, Any]] = []
    open_runs: dict[str, dict[str, Any]] = {}
    for event in events:
        run_id = event.payload.get("run_id") if event.source in (
            RUN_START_SOURCE, RUN_END_SOURCE) else None
        if event.source == RUN_START_SOURCE and run_id:
            open_runs[str(run_id)] = {
                "run_id": str(run_id), "start_wall_ns": event.wall_ns,
                "end_wall_ns": None, "complete": False}
        elif event.source == RUN_END_SOURCE and run_id:
            entry = open_runs.pop(str(run_id), None)
            if entry is None:
                entry = {"run_id": str(run_id), "start_wall_ns": None,
                         "end_wall_ns": event.wall_ns, "complete": True}
            entry["end_wall_ns"] = event.wall_ns
            entry["complete"] = True
            runs.append(entry)
    for entry in open_runs.values():
        runs.append(entry)
    runs.sort(key=lambda run: (run["start_wall_ns"] or 0))
    return {"root": str(root), "events": events, "runs": runs}


def _run_of(wall_ns: int, runs: Sequence[dict[str, Any]]
            ) -> dict[str, Any] | None:
    for run in runs:
        start = run["start_wall_ns"]
        if start is None:
            continue
        end = run["end_wall_ns"]
        if end is None or end < start:
            if wall_ns >= start:
                return run
        elif start <= wall_ns <= end:
            return run
    return None


def build_judged(loaded: dict[str, Any]) -> tuple[list[JudgedEvent], dict[str, Any]]:
    """把判定事件读成协议的分析单元，并按"运行边界（换源时间戳）"归侧。"""
    events: list[RawEvent] = loaded["events"]
    runs: list[dict[str, Any]] = loaded["runs"]

    sides_per_run: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter)
    for event in events:
        if event.source != VERIFIER_SOURCE:
            continue
        verification = event.payload.get("environment_verification") or {}
        source_path = (verification.get("source") or {}).get("path") or ""
        if not source_path:
            continue
        run = _run_of(event.wall_ns, runs)
        if run is not None:
            sides_per_run[run["run_id"]][_side_from_source(source_path)] += 1
    run_side: dict[str, str] = {
        run_id: next(iter(counter)) for run_id, counter in sides_per_run.items()
        if len(counter) == 1}

    rows: list[JudgedEvent] = []
    unattributed = 0
    for event in events:
        if event.source != VERIFIER_SOURCE:
            continue
        payload = event.payload
        verification = payload.get("environment_verification") or {}
        chain = verification.get("chain_task")
        statement = verification.get("statement")
        answer = verification.get("independent_answer")
        second_answer = None
        content_id = None
        family = "other"
        expected_symbols = None
        correct = False
        whole_correct = payload.get("status") == "VERIFIED"
        if isinstance(chain, dict):
            family = "chain"
            first = chain.get("step1") or {}
            second = chain.get("step2") or {}
            statement = first.get("statement") or chain.get("first_statement")
            answer = first.get("canonical_answer")
            second_answer = second.get("canonical_answer")
            expected_symbols = first.get("expected_symbols")
            correct = first.get("status") == "VERIFIED"
            if statement is not None and answer is not None:
                content_id = json.dumps(
                    [statement, answer, second.get("operator"),
                     second.get("right_operand")],
                    ensure_ascii=False, separators=(",", ":"))
        elif verification.get("problem_id") and statement is not None:
            family = "single"
            if answer is not None:
                content_id = json.dumps([statement, answer],
                                        ensure_ascii=False, separators=(",", ":"))
            correct = payload.get("status") == "VERIFIED"
            whole_correct = correct
        produced = str(verification.get("produced_symbols") or "")
        well_formed, complete = _well_formed(produced, expected_symbols)
        run = _run_of(event.wall_ns, runs)
        side = run_side.get(run["run_id"], "unattributed") if run else "unattributed"
        if side == "unattributed":
            unattributed += 1
        rows.append(JudgedEvent(
            index=len(rows), event_id=event.event_id, wall_ns=event.wall_ns,
            mono_ns=event.mono_ns, run_id=(run or {}).get("run_id"),
            side=side, family=family, status=str(payload.get("status") or ""),
            reason_code=_reason_code(str(payload.get("reason") or "")),
            statement=statement, answer=answer, second_answer=second_answer,
            content_id=content_id, produced=produced,
            produced_symbol=(produced[:1] if produced else ""),
            well_formed=well_formed, complete_length=complete,
            correct=correct, whole_correct=whole_correct))

    attribution = {
        "method": ("归侧只用两条读得到的事实：①有源路径的判定事件按源文件名词干判侧；"
                   "②没有源路径的判定事件（stall / 后观察不可用 / 无题当前）按它落在"
                   "哪个**运行窗口**归到该窗口的侧。运行窗口的 wall 时间戳就是"
                   "换源时间戳（run_start/run_end 事件）；窗口里一条有源事件都没有就记"
                   "unattributed，绝不猜"),
        "sides_per_run": {run_id: dict(counter)
                          for run_id, counter in sides_per_run.items()},
        "window_side": run_side,
        "runs": runs,
        "switch_timestamps_wall_ns": {
            run["run_id"]: {"start": run["start_wall_ns"],
                            "end": run["end_wall_ns"]}
            for run in runs},
        "verifier_events_without_side": unattributed,
        "unattributed_share": (unattributed / len(rows)) if rows else None,
    }
    return rows, attribution


# ---------------------------------------------------------------------------
# 零假设 / 置换检验 / 自举（全部确定性：同 seed 同结果）
# ---------------------------------------------------------------------------
def _clustered_null(sizes_by_problem: Sequence[int],
                    sampled_marginal: dict[str, float], statistic,
                    *, permutations: int, seed: int
                    ) -> tuple[dict[str, Any], list[float]]:
    """按题聚类的置换零分布：每道题按它的呈现次数、从边际独立抽同样多次。

    题的呈现次数被保留 ⇒ 题内相关进入零分布（"按题聚类"的含义）；统计量每次都重算，
    因此任何统计量都能用同一台机器。
    """
    if not sampled_marginal or not sizes_by_problem:
        return {"available": False}, []
    sampler = _Categorical(sorted(sampled_marginal),
                           [sampled_marginal[key] for key in sorted(sampled_marginal)])
    source = random.Random(seed)
    draws: list[float] = []
    for _ in range(permutations):
        draws.append(float(statistic(
            [[sampler.draw(source) for _ in range(size)]
             for size in sizes_by_problem])))
    ordered = sorted(draws)
    summary = {
        "available": True, "permutations": permutations, "seed": seed,
        "null_mean": sum(draws) / len(draws),
        "null_p95": _percentile(ordered, 0.95),
        "null_max": ordered[-1],
        "resolution": 1.0 / (permutations + 1),
        "declaration": ("零分布 = 每道题按它的呈现次数、从'她自己的产出边际'独立抽样；"
                        "题内相关由每题的呈现次数保留"),
    }
    return summary, draws


def _answer_permutation_draws(block_symbols: Sequence[Sequence[str]],
                              answers: Sequence[str | None], statistic, *,
                              permutations: int, seed: int
                              ) -> tuple[dict[str, Any], list[float]]:
    """**按题聚类的置换检验**：把"题 → 答案"的标签在题目之间整块重排。

    这样保住三件事：①她的产出序列（顺序、题内一致、边际）原样不动；②每道题的
    呈现次数（聚类结构）原样不动；③这一批的答案多重集原样不动。被破坏的只有
    "哪道题的答案是哪个"这一个关联 ⇒ 零假设 = "她的产出与题目身份无关"。
    """
    if not block_symbols or not any(answer is not None for answer in answers):
        return {"available": False}, []
    source = random.Random(seed)
    order = list(range(len(answers)))
    draws: list[float] = []
    for _ in range(permutations):
        source.shuffle(order)
        permuted = [answers[index] for index in order]
        draws.append(float(statistic(block_symbols, permuted)))
    ordered = sorted(draws)
    return {
        "available": True, "permutations": permutations, "seed": seed,
        "null_mean": sum(draws) / len(draws),
        "null_p95": _percentile(ordered, 0.95), "null_max": ordered[-1],
        "resolution": 1.0 / (permutations + 1),
        "permutation": "题目之间整块重排答案标签（按题聚类）",
    }, draws


def _permutation_p(observed: float, null_draws: Sequence[float]) -> float:
    hits = sum(1 for value in null_draws if value >= observed)
    return (1 + hits) / (1 + len(null_draws))


def _cluster_bootstrap_ci(values: Sequence[float], groups: Sequence[Any], *,
                          statistic, bootstrap: int, seed: int) -> dict[str, Any]:
    """按题聚类的自举区间（重抽题目，题内事件整块带走；同 seed 同结果）。"""
    grouped = _grouped(values, groups)
    keys = [key for key, entries in grouped.items() if entries]
    if not keys:
        return {"available": False}
    source = random.Random(seed)
    draws = []
    for _ in range(bootstrap):
        resampled: list[float] = []
        for _ in range(len(keys)):
            resampled.extend(grouped[keys[source.randrange(len(keys))]])
        draws.append(float(statistic(resampled)))
    ordered = sorted(draws)
    return {
        "available": True, "bootstrap": bootstrap, "seed": seed,
        "ci95_low": _percentile(ordered, 0.025),
        "ci95_high": _percentile(ordered, 0.975),
        "median": _percentile(ordered, 0.5),
        "declaration": "重抽单位 = 题目内容身份（题内事件整块带走）",
    }


def _icc_one_way(values: Sequence[float], groups: Sequence[Any]) -> dict[str, Any]:
    """题内相关系数（单因素 ANOVA 估计量；负值截断到 0，只用于功效计算）。"""
    grouped = _grouped(values, groups)
    clusters = [entries for entries in grouped.values() if entries]
    total = sum(len(entries) for entries in clusters)
    if len(clusters) < 2 or total <= len(clusters):
        return {"available": False, "reason": "题目数或题内重复数不足"}
    mean = sum(sum(entries) for entries in clusters) / total
    count = len(clusters)
    cluster_means = [sum(entries) / len(entries) for entries in clusters]
    ms_between = sum(len(entries) * (cluster_mean - mean) ** 2
                     for entries, cluster_mean in zip(clusters, cluster_means)) \
        / (count - 1)
    within = sum((value - cluster_mean) ** 2
                 for entries, cluster_mean in zip(clusters, cluster_means)
                 for value in entries)
    ms_within = within / (total - count) if total > count else 0.0
    mean_size = total / count
    denominator = ms_between + (mean_size - 1) * ms_within
    raw = ((ms_between - ms_within) / denominator) if denominator else 0.0
    clamped = max(0.0, raw)
    return {
        "available": True, "icc_estimate": clamped, "raw_estimate": raw,
        "clamped_to_zero": raw < 0.0, "mean_cluster_size": mean_size,
        "design_effect": 1.0 + (mean_size - 1.0) * clamped,
        "declaration": ("单因素 ANOVA：ρ=(MSB−MSW)/(MSB+(m̄−1)MSW)；负值截断到 0。"
                        "只用于功效计算，不参与判据"),
    }


# ---------------------------------------------------------------------------
# 基线（同侧、同批；当场复算；取较大者）
# ---------------------------------------------------------------------------
def _constant_symbol_baseline(productions: Sequence[str],
                              answers: Sequence[str | None]) -> dict[str, Any]:
    counts = collections.Counter(symbol for symbol in productions if symbol)
    valid = [answer for answer in answers if answer is not None]
    if not counts or not valid:
        return {"available": False}
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    top, top_count = ranked[0]
    hits = sum(1 for answer in valid if answer == top)
    return {
        "available": True, "top_symbol": top, "top_symbol_count": top_count,
        "top_symbol_share_of_productions": top_count / sum(counts.values()),
        "hit_rate": hits / len(valid), "n": len(valid),
        "derivation": ("命中率 = P(答案 == 她最高频产出符号)；答案来自**这一侧这一批**"
                       "被判定题目，不是任何硬编码的 1/10 或 1/11"),
    }


def _marginal_independent_baseline(productions: Sequence[str],
                                   answers: Sequence[str | None]) -> dict[str, Any]:
    production_marginal = _marginal(collections.Counter(
        symbol for symbol in productions if symbol))
    answer_marginal = _marginal(collections.Counter(
        answer for answer in answers if answer is not None))
    if not production_marginal or not answer_marginal:
        return {"available": False}
    expectation = sum(probability * answer_marginal.get(symbol, 0.0)
                      for symbol, probability in production_marginal.items())
    return {
        "available": True, "expectation": expectation,
        "production_marginal": dict(sorted(production_marginal.items())),
        "answer_marginal": dict(sorted(answer_marginal.items())),
        "derivation": "期望 = Σ_s P(产出=s)·P(答案=s)，两个边际都来自**这一侧这一批**",
    }


# ---------------------------------------------------------------------------
# （侧别 × 题族）分析块
# ---------------------------------------------------------------------------
def analyze_side_family(rows: Sequence[JudgedEvent], *, label: str,
                        seed: int, permutations: int, bootstrap: int,
                        alpha: float, power: float) -> dict[str, Any]:
    task_events = [row for row in rows if row.family != "other"]
    productions = [row for row in task_events if row.produced]
    judged = [row for row in productions if row.content_id]

    multiplicity = collections.Counter(row.content_id for row in judged)
    histogram = collections.Counter(multiplicity.values())
    distinct_problems = len(multiplicity)
    answer_of: dict[str, str | None] = {}
    first_row: dict[str, JudgedEvent] = {}
    any_correct: dict[str, bool] = {key: False for key in multiplicity}
    first_correct: dict[str, bool] = {}
    for row in judged:
        answer_of.setdefault(row.content_id, row.answer)
        first_row.setdefault(row.content_id, row)
        any_correct[row.content_id] = (any_correct[row.content_id] or row.correct)
    for key, row in first_row.items():
        first_correct[key] = row.correct

    first_presentation: dict[str, JudgedEvent] = {}
    for row in task_events:
        if row.content_id:
            first_presentation.setdefault(row.content_id, row)

    correct_productions = sum(1 for row in judged if row.correct)
    well_formed_rows = [row for row in judged if row.well_formed]
    well_formed_correct = sum(1 for row in well_formed_rows if row.correct)
    complete_rows = [row for row in judged if row.complete_length]
    production_symbols = [row.produced_symbol for row in judged]
    answers = [row.answer for row in judged]

    block: dict[str, Any] = {
        "label": label,
        "denominators": {
            DENOMINATOR_ALL_EVENTS: len(rows),
            "task_events": len(task_events),
            DENOMINATOR_JUDGED_PRODUCTIONS: len(judged),
            DENOMINATOR_DISTINCT_PROBLEMS: distinct_problems,
            "distinct_problems_with_any_presentation": len(first_presentation),
        },
        "content_identity": {
            "unit": (CHAIN_CONTENT_ID_UNIT if label.endswith("chain")
                     else SINGLE_CONTENT_ID_UNIT),
            "family": label.split(":")[-1],
            "distinct_problems": distinct_problems,
            "repeat_multiplicity_histogram": {
                str(size): count for size, count in sorted(histogram.items())},
            "repeat_max": max(histogram) if histogram else None,
            "repeat_mean": (len(judged) / distinct_problems
                            if distinct_problems else None),
            "sum_of_repeats_equals_judged_productions": (
                sum(size * count for size, count in histogram.items()) == len(judged)),
            "assertion": "Σ_题 重复次数 == 判定事件数（协议第 1 条自洽断言）",
        },
        "rates": {
            DENOMINATOR_ALL_EVENTS: {
                "name": "legacy_verdict_rate",
                "numerator": sum(1 for row in rows if row.status == "VERIFIED"),
                "denominator": len(rows),
                "rate": (sum(1 for row in rows if row.status == "VERIFIED") / len(rows))
                if rows else None,
                "declaration": ("旧口径：分子 VERIFIED、分母**全部判定事件**"
                                "（含 stall / 空产出）；只作对照，不作判据"),
            },
            DENOMINATOR_JUDGED_PRODUCTIONS: {
                "name": "per_event_production_rate",
                "numerator": correct_productions, "denominator": len(judged),
                "rate": (correct_productions / len(judged)) if judged else None,
                "declaration": "按次产出率：一次'有题且产出了符号'的判定算一次",
            },
            DENOMINATOR_DISTINCT_PROBLEMS: {
                "name": "per_problem_first_attempt_rate",
                "numerator": sum(1 for key in first_correct if first_correct[key]),
                "denominator": distinct_problems,
                "rate": (sum(1 for key in first_correct if first_correct[key])
                         / distinct_problems) if distinct_problems else None,
                "companion_first_presentation_rate": (
                    sum(1 for row in first_presentation.values() if row.correct)
                    / len(first_presentation)) if first_presentation else None,
                "companion_first_presentation_denominator": len(first_presentation),
                "declaration": ("按题首次尝试率：分母 = 不同题目数；分子 = 该题的**第一次"
                                "有产出判定**写对。伴随口径把空产出也算一次呈现"),
            },
            "per_problem_any_attempt_rate": {
                "name": "per_problem_any_attempt_rate",
                "numerator": sum(1 for key in any_correct if any_correct[key]),
                "denominator": distinct_problems,
                "rate": (sum(1 for key in any_correct if any_correct[key])
                         / distinct_problems) if distinct_problems else None,
                "declaration": "按题任一尝试率：该题任意一次产出写对即算写对",
            },
            "well_formed_production_rate": {
                "name": "well_formed_production_rate",
                "numerator": sum(1 for row in task_events if row.well_formed),
                "denominator": len(task_events),
                "rate": (sum(1 for row in task_events if row.well_formed)
                         / len(task_events)) if task_events else None,
                "declaration": "良构产出率：分母 = 有题事件（含空产出）",
            },
            "correct_given_well_formed": {
                "name": "correct_given_well_formed",
                "numerator": well_formed_correct, "denominator": len(well_formed_rows),
                "rate": (well_formed_correct / len(well_formed_rows))
                if well_formed_rows else None,
                "declaration": "良构条件下正确率：只在良构产出上算",
            },
            "complete_length_production_rate": {
                "name": "complete_length_production_rate",
                "numerator": len(complete_rows), "denominator": len(task_events),
                "rate": (len(complete_rows) / len(task_events)) if task_events else None,
                "declaration": "长度完整产出率：良构且长度 == 规范答案符号数",
            },
        },
        "production_diversity": {
            "productions": len(productions),
            "distinct_symbols": len({symbol for symbol in production_symbols if symbol}),
            "entropy_bits": _entropy(collections.Counter(
                symbol for symbol in production_symbols if symbol)),
            "top_symbol": (collections.Counter(
                symbol for symbol in production_symbols
                if symbol).most_common(1) or [(None, 0)])[0][0],
        },
    }

    # -- 零假设：两条基线取较大者 + 按题聚类的置换 p（两个口径都报） -----------
    sizes = [multiplicity[key] for key in multiplicity]
    block_symbols = [list(entries) for entries in _grouped(
        [row.produced_symbol for row in judged],
        [row.content_id for row in judged]).values()]
    first_symbols = [first_row[key].produced_symbol for key in multiplicity]

    def _accuracy(blocks: Sequence[Sequence[str]],
                  permuted: Sequence[str | None]) -> float:
        hits = 0
        total = 0
        for symbols, answer in zip(blocks, permuted):
            for symbol in symbols:
                total += 1
                if answer is not None and symbol == answer:
                    hits += 1
        return hits / total if total else 0.0

    def _first_accuracy(blocks: Sequence[Sequence[str]],
                        permuted: Sequence[str | None]) -> float:
        hits = sum(1 for symbols, answer in zip(blocks, permuted)
                   if symbols and answer is not None and symbols[0] == answer)
        return hits / len(blocks) if blocks else 0.0

    def _caliber(productions: Sequence[str], problem_answers: Sequence[str | None],
                 *, statistic, observed: float | None, block_list, seed_offset: int
                 ) -> dict[str, Any]:
        constant = _constant_symbol_baseline(productions, problem_answers)
        marginal = _marginal_independent_baseline(productions, problem_answers)
        candidates = [entry["hit_rate"] for entry in (constant,)
                      if entry.get("available")]
        candidates += [entry["expectation"] for entry in (marginal,)
                       if entry.get("available")]
        bar = max(candidates) if candidates else None
        summary, draws = _answer_permutation_draws(
            block_list, problem_answers, statistic, permutations=permutations,
            seed=seed + seed_offset)
        p_value = (_permutation_p(observed, draws)
                   if (draws and observed is not None) else None)
        below_p = None
        if observed is not None and bar is not None and block_list:
            count = sum(len(entry) for entry in block_list)
            standard_error = math.sqrt(max(bar * (1.0 - bar), 1e-12) / max(1, count))
            below_p = _NORMAL.cdf((observed - bar) / standard_error)
        if observed is None or bar is None:
            verdict = "INSUFFICIENT_SAMPLE"
        elif observed > bar and p_value is not None and p_value < alpha:
            verdict = "ABOVE_BASELINE"
        elif observed <= bar:
            verdict = ("BELOW_BASELINE"
                       if (below_p is not None and below_p < alpha / 2.0)
                       else "INDISTINGUISHABLE")
        else:
            verdict = "INDISTINGUISHABLE"
        distinct_answers = sorted({answer for answer in problem_answers
                                   if answer is not None})
        return {
            "observed_rate": observed,
            "constant_top_symbol": constant,
            "marginal_independent": marginal,
            "max_of_two_baselines": bar,
            "max_of_two_baselines_used_as_bar": True,
            "uniform_symbol_reference": {
                "value": (1.0 / len(distinct_answers)) if distinct_answers else None,
                "derivation": "1 / 本批出现过的不同答案个数（当场复算）",
                "not_a_criterion": True,
                "declaration": ("协议禁止把 1/10 或 1/11 当判据——脚本里没有这两个"
                                "常量；判据只能取两条当场复算基线的较大者"),
            },
            "clustered_permutation_p": p_value,
            "clustered_permutation_null": summary,
            "below_baseline_p": below_p,
            "verdict": verdict, "alpha": alpha,
            "verdict_words": {
                "ABOVE_BASELINE": "高于两条基线中的较大者且聚类置换 p < alpha",
                "INDISTINGUISHABLE": "与零假设无法区分",
                "BELOW_BASELINE": "低于零假设（单侧 p < alpha/2）",
                "INSUFFICIENT_SAMPLE": "样本不足，不作判断",
            },
        }

    observed_rate = (correct_productions / len(judged)) if judged else None
    observed_first = (sum(1 for key in first_correct if first_correct[key])
                      / distinct_problems) if distinct_problems else None
    block["null_model"] = dict(
        _caliber(production_symbols, answers, statistic=_accuracy,
                 observed=observed_rate, block_list=block_symbols, seed_offset=0),
        caliber="per_event（按次；分母 = 有题产出判定数）",
        cluster_bootstrap_ci=_cluster_bootstrap_ci(
            [1.0 if row.correct else 0.0 for row in judged],
            [row.content_id for row in judged],
            statistic=lambda values: (sum(values) / len(values)) if values else 0.0,
            bootstrap=bootstrap, seed=seed))
    block["null_model_per_problem"] = dict(
        _caliber(first_symbols, answers, statistic=_first_accuracy,
                 observed=observed_first,
                 block_list=[[symbol] for symbol in first_symbols], seed_offset=3),
        caliber="per_problem（按题；分母 = 不同题目数，每道题只取首次尝试）",
        cluster_bootstrap_ci=_cluster_bootstrap_ci(
            [1.0 if first_correct[key] else 0.0 for key in multiplicity],
            list(multiplicity),
            statistic=lambda values: (sum(values) / len(values)) if values else 0.0,
            bootstrap=bootstrap, seed=seed + 3))

    # -- 一等判据：产出是否依赖输入 -------------------------------------------
    # 呈现单元 = **同题连续判定的最大段（episode）**：运行声明了
    # `pinned-until-judged`，同一道题会在当前窗口里被连续判定好几次；那几次不是
    # "多次呈现"，而是同一次呈现里的连续记账。按 episode 折叠后，"多次呈现"才
    # 名副其实（与"同一滞后的其它题对"的时间近邻控制配套使用）。
    episodes: list[tuple[str, str]] = []  # (content_id, 该段第一次产出的符号)
    pinned_judgements = 0
    previous_id: str | None = None
    for row in judged:
        if row.content_id != previous_id:
            episodes.append((row.content_id, row.produced_symbol))
        else:
            pinned_judgements += 1
        previous_id = row.content_id
    episode_symbols = collections.OrderedDict()
    for key, symbol in episodes:
        episode_symbols.setdefault(key, []).append(symbol)
    repeated = {key: entries for key, entries in episode_symbols.items()
                if len(entries) >= 2}
    sequences = list(repeated.values())

    def _majority_share(draws: Sequence[Sequence[str]]) -> float:
        hits = 0
        total = 0
        for symbols in draws:
            if not symbols:
                continue
            total += len(symbols)
            hits += max(collections.Counter(symbols).values())
        return hits / total if total else 0.0

    def _pair_agreement(draws: Sequence[Sequence[str]]) -> float:
        pairs = 0
        agreements = 0
        for symbols in draws:
            counts = collections.Counter(symbols)
            pairs += len(symbols) * (len(symbols) - 1) / 2
            agreements += sum(count * (count - 1) / 2 for count in counts.values())
        return agreements / pairs if pairs else 0.0

    observed_majority = _majority_share(sequences)
    observed_pairs = _pair_agreement(sequences)
    repeated_marginal = _marginal(collections.Counter(
        symbol for entries in sequences for symbol in entries))
    majority_null, majority_draws = _clustered_null(
        [len(entries) for entries in sequences], repeated_marginal,
        _majority_share, permutations=permutations, seed=seed + 1)
    pair_null, pair_draws = _clustered_null(
        [len(entries) for entries in sequences], repeated_marginal,
        _pair_agreement, permutations=permutations, seed=seed + 2)
    majority_p = (_permutation_p(observed_majority, majority_draws)
                  if sequences else None)
    pair_p = _permutation_p(observed_pairs, pair_draws) if sequences else None

    # 时间近邻控制：同一道题的多次呈现往往在时间上更近，而她的产出序列本身有时间
    # 自相关 ⇒ 必须与"同一滞后的其它题对"比，否则会把自相关误读成"读题"。
    episode_symbols_in_order = [symbol for _, symbol in episodes]
    count = len(episode_symbols_in_order)
    repeated_pairs: list[tuple[int, int]] = []
    lag_weights: collections.Counter = collections.Counter()
    for key, symbol_list in repeated.items():
        positions = sorted(index for index, (identifier, _) in enumerate(episodes)
                           if identifier == key)
        for left in range(len(positions)):
            for right in range(left + 1, len(positions)):
                repeated_pairs.append((positions[left], positions[right]))
                lag_weights[positions[right] - positions[left]] += 1
    agreement_by_lag: dict[int, float] = {}
    for lag in sorted(lag_weights):
        pairs_at_lag = count - lag
        if pairs_at_lag <= 0:
            continue
        agreements = sum(1 for index in range(pairs_at_lag)
                         if episode_symbols_in_order[index]
                         == episode_symbols_in_order[index + lag])
        agreement_by_lag[lag] = agreements / pairs_at_lag
    weight_total = sum(lag_weights.values())
    proximity_expected = (sum(weight * agreement_by_lag[lag]
                              for lag, weight in lag_weights.items()
                              if lag in agreement_by_lag) / weight_total
                          if weight_total else None)
    proximity_se = (math.sqrt(max(proximity_expected * (1 - proximity_expected), 1e-12)
                              / weight_total)
                    if proximity_expected is not None and weight_total else None)
    same_symbol_pairs = sum(
        1 for left, right in repeated_pairs
        if episode_symbols_in_order[left] == episode_symbols_in_order[right])
    same_problem_agreement = ((same_symbol_pairs / len(repeated_pairs))
                              if repeated_pairs else None)
    proximity = {
        "same_problem_pairs": len(repeated_pairs),
        "same_problem_agreement": same_problem_agreement,
        "lag_matched_expected_agreement": proximity_expected,
        "lag_matched_standard_error": proximity_se,
        "median_lag_presentations": (
            _percentile(sorted(lag_weights.elements()), 0.5)
            if lag_weights else None),
        "adjacent_presentation_agreement": agreement_by_lag.get(1),
        "agreement_by_lag": {str(lag): value
                             for lag, value in sorted(agreement_by_lag.items())},
        "exceeds_proximity_control": (
            (same_problem_agreement > proximity_expected + 1.96 * proximity_se)
            if (same_problem_agreement is not None and proximity_expected is not None
                and proximity_se is not None) else None),
        "declaration": ("同一滞后的**其它题对**的一致率作为时间近邻控制；"
                        "同题对一致率若不高于它，就不能说'产出依赖输入'"
                        "（她的产出序列本身有时间自相关）"),
    }
    proximity_ok = (proximity["exceeds_proximity_control"] is not False)
    if not sequences:
        dependence = "INSUFFICIENT_SAMPLE"
    elif (majority_p is not None and majority_p < alpha
          and observed_majority > (majority_null.get("null_mean") or 0.0)
          and proximity_ok):
        dependence = "LIT"
    else:
        dependence = "DARK"
    block["input_dependence"] = {
        "statistic": "majority_share_within_repeated_presentations",
        "presentation_unit": "同题连续判定的最大段（episode）折叠后的首次产出",
        "declaration": ("同一道题被多次呈现时，'她重复同一符号'的实测频率 vs "
                        "'按她自己的产出边际独立抽样、按题聚类'的期望（置换检验）；"
                        "再与同滞后的其它题对比较，排除时间自相关"),
        "problems_repeated": len(repeated),
        "presentations_included": sum(len(entries) for entries in repeated.values()),
        "judgements_included": sum(1 for row in judged
                                  if row.content_id in repeated),
        "pinned_repeat_judgements": pinned_judgements,
        "observed_majority_share": observed_majority,
        "null_majority_share": majority_null,
        "p_value": majority_p,
        "pair_agreement_rate": observed_pairs,
        "pair_agreement_null": pair_null,
        "pair_agreement_p_value": pair_p,
        "proximity_control": proximity,
        "verdict": dependence,
        "verdict_rule": ("LIT 需要同时满足：①置换 p < alpha；②实测一致率高于零分布"
                         "均值；③同题对一致率显著高于同滞后的其它题对（时间近邻控制）"),
        "verdict_words": {
            "LIT": "产出依赖输入（判据亮）",
            "DARK": "检不出'产出依赖输入'（判据不亮）",
            "INSUFFICIENT_SAMPLE": "没有重复呈现的题目 ⇒ 判据不可用",
        },
        "first_class": True,
    }

    # -- 功效（最小可测效应 + 所需题目数） ------------------------------------
    icc = _icc_one_way([1.0 if row.correct else 0.0 for row in judged],
                       [row.content_id for row in judged])
    block["power"] = _power_block(
        baseline=block["null_model"].get("max_of_two_baselines"),
        observed_rate=observed_rate, distinct_problems=distinct_problems,
        icc=icc, alpha=alpha, power=power)

    # -- 判失归侧并列报出 ------------------------------------------------------
    reasons = collections.Counter(row.reason_code for row in rows)
    stalled = sum(reasons.get(code, 0) for code in STALL_REASON_CODES)
    block["loss_attribution"] = {
        "reason_codes": dict(sorted(reasons.items(), key=lambda item: -item[1])),
        "stalled_events": stalled,
        "stall_share_of_side_verifier_events": (stalled / len(rows)) if rows else None,
        "produced_into_void_events": reasons.get("produced-into-void", 0),
        "empty_production_events": sum(1 for row in task_events if not row.produced),
        "declaration": ("判失 = 理由码 stalled-window / after-observation-unavailable；"
                        "分母是本侧全部判定事件；本块的任何率都必须与这个占比并列读"),
    }
    return block


def _power_block(*, baseline: float | None, observed_rate: float | None,
                 distinct_problems: int, icc: dict[str, Any], alpha: float,
                 power: float) -> dict[str, Any]:
    """最小可测效应 + 所需题目数（正态近似的**声明式**算法）。"""
    block: dict[str, Any] = {
        "alpha_one_sided": alpha, "target_power": power,
        "declaration": ("单侧两比例正态近似："
                        "n_eff = (z_α·√(p0(1−p0)) + z_β·√(p1(1−p1)))² / (p1−p0)²，"
                        "所需**不同题目数** = ceil(n_eff × DEFF)，"
                        "DEFF = 1 + (m̄−1)·ρ（ρ 由本侧数据估出，见 icc）"),
    }
    if baseline is None:
        block["available"] = False
        return block
    design_effect = icc.get("design_effect", 1.0) if icc.get("available") else 1.0
    block.update({
        "available": True, "baseline": baseline, "observed_rate": observed_rate,
        "distinct_problems": distinct_problems, "design_effect": design_effect,
        "icc": icc,
        "minimum_detectable_effect": _mde(baseline, distinct_problems,
                                          design_effect, alpha, power),
    })
    for multiple in (1.25, 1.5, 2.0):
        target = baseline * multiple
        if target >= 1.0:
            continue
        key = f"required_problems_for_{str(multiple).replace('.', '_')}x_baseline"
        block[key] = _required_problems(baseline, target, design_effect, alpha, power)
    return block


def _z(probability: float) -> float:
    return _NORMAL.inv_cdf(probability)


def _required_problems(p0: float, p1: float, design_effect: float,
                       alpha: float, power: float) -> int:
    if not (0.0 < p0 < 1.0) or not (0.0 < p1 < 1.0) or p1 <= p0:
        return 0
    numerator = (_z(1 - alpha) * math.sqrt(p0 * (1 - p0))
                 + _z(power) * math.sqrt(p1 * (1 - p1))) ** 2
    return int(math.ceil(numerator / (p1 - p0) ** 2 * design_effect))


def _mde(p0: float, n_problems: int, design_effect: float,
         alpha: float, power: float) -> dict[str, Any]:
    effective = n_problems / design_effect if design_effect else 0.0
    if effective <= 0 or not (0.0 < p0 < 1.0):
        return {"available": False}
    low, high = p0, 1.0
    for _ in range(80):
        middle = (low + high) / 2
        if _required_problems(p0, middle, 1.0, alpha, power) <= effective:
            high = middle
        else:
            low = middle
    return {
        "available": True, "absolute": high - p0, "rate": high,
        "multiple_of_baseline": (high / p0) if p0 else None,
        "effective_n": effective,
    }


# ---------------------------------------------------------------------------
# 时间（一律 wall time；断言不过就拒绝给周期结论）
# ---------------------------------------------------------------------------
def timing_block(loaded: dict[str, Any], *,
                 cadence_seconds: float | None) -> dict[str, Any]:
    events: list[RawEvent] = loaded["events"]
    runs: list[dict[str, Any]] = loaded["runs"]
    mono_decreases = sum(1 for left, right in zip(events, events[1:])
                         if left.mono_ns > right.mono_ns)
    action_stamps = [event.wall_ns for event in events
                     if event.source == ACTION_SOURCE]
    intervals: list[float] = []
    for left, right in zip(action_stamps, action_stamps[1:]):
        left_run = _run_of(left, runs)
        if left_run is None or left_run is not _run_of(right, runs):
            continue  # 换源/换运行之间的间隔不是"周期"
        intervals.append((right - left) / 1e9)
    ordered = sorted(intervals)
    assertions = [{
        "id": "wall-time-is-the-only-time-base",
        "statement": "任何时长/顺序只来自 wall_time_ns；monotonic_ns 不参与",
        "status": "PASS",
    }, {
        "id": "monotonic-clock-agrees-with-wall-order",
        "statement": ("按 wall 时间排好序后 monotonic_ns 必须非递减"
                      "（否则 monotonic_ns 不能当顺序/周期来源）"),
        "observed_decreasing_pairs": mono_decreases,
        "status": "PASS" if mono_decreases == 0 else "VIOLATED",
        "consequence": ("monotonic_ns 与 wall_time_ns 有一致性缺口 ⇒ "
                        "monotonic_ns 一律不用于任何时长结论")
        if mono_decreases else None,
    }]
    block: dict[str, Any] = {
        "time_base": "wall_time_ns", "monotonic_ns_used_for_durations": False,
        "declaration": ("时间一律用 wall time；monotonic_ns 跨段不可比"
                        "（旧尺子据它算出过 68 小时的'周期'）"),
        "decision_events": len(action_stamps),
        "assertions": assertions,
        "raw_interval_observations": {
            "label": "原始观测（不是周期结论）",
            "within_run_step_intervals": len(ordered),
            "median_seconds": _percentile(ordered, 0.5),
            "p90_seconds": _percentile(ordered, 0.9),
            "max_seconds": ordered[-1] if ordered else None,
        },
        "cycle_claim": None,
    }
    if cadence_seconds is not None and ordered:
        limit = CYCLE_LIMIT_MULTIPLE * cadence_seconds
        violations = [value for value in ordered if value > limit]
        block["declared_cadence_seconds"] = cadence_seconds
        block["cycle_limit_seconds"] = limit
        block["assertions"].append({
            "id": "cycle-within-10x-declared-cadence",
            "statement": ("单个'周期'（同一运行内相邻两次主体决策事件的 wall 间隔）"
                          f"不得超过声明节奏的 {CYCLE_LIMIT_MULTIPLE:g} 倍"),
            "declared_cadence_seconds": cadence_seconds,
            "limit_seconds": limit, "violating_intervals": len(violations),
            "max_seconds": ordered[-1],
            "status": "PASS" if not violations else "VIOLATED",
        })
        block["cycle_claim"] = ({
            "status": "ACCEPTED", "median_seconds": _percentile(ordered, 0.5),
            "p90_seconds": _percentile(ordered, 0.9), "max_seconds": ordered[-1]}
            if not violations else {
                "status": "REJECTED_BY_TIMING_ASSERTION",
                "reason": ("有周期超过声明节奏的 "
                           f"{CYCLE_LIMIT_MULTIPLE:g} 倍上限 ⇒ 协议禁止照算周期结论，"
                           "只保留原始观测"),
                "violating_intervals": len(violations),
                "worst_seconds": max(violations)})
    else:
        block["cycle_claim"] = {
            "status": "NOT_ATTEMPTED",
            "reason": "没有 --cadence-seconds（声明节奏）或没有决策事件"}
    return block


# ---------------------------------------------------------------------------
# 材料验收（可选：给语料）
# ---------------------------------------------------------------------------
_SCAN_CACHE: dict[tuple, dict[str, Any]] = {}


def _corpus_streams(corpus: Path) -> list[Path]:
    if corpus.is_dir():
        named = [corpus / f"{name}.txt" for name in ("train", "heldout")
                 if (corpus / f"{name}.txt").is_file()]
        return named or sorted(corpus.glob("*.txt"))
    return [corpus] if corpus.is_file() else []


def _math_scanner(*, family: str) -> Any:
    """环境自己的扫描器（链式 / 单步共用同一个验证器与同一份语句语法）。"""
    verifier = MathIndependentVerifier()
    if family == "chain":
        declaration = resolve_chain_declaration(
            mechanism="math-chain-two-step-v1", separator=";",
            previous_result_token="?", operators=tuple(verifier.operators),
            operand_digit_limit=verifier.operand_digit_limit)
        return ChainTaskScanner(verifier, declaration)
    return verifier


def _is_chain_scanner(scanner: Any) -> bool:
    return isinstance(scanner, ChainTaskScanner)


def _unit_facts(scanner: Any, unit: Any, *, family: str) -> tuple[str, str, int]:
    """（语句, 规范答案, 语句在整条流里的结束位置）；链式取**第一步**（协议第 1 条）。"""
    if family == "chain":
        return (unit.first.statement, scanner.first_answer(unit),
                unit.first.source_position + len(unit.first.statement))
    return (unit.statement, scanner.canonical_answer(unit),
            unit.source_position + len(unit.statement))


def _iter_units(scanner: Any, text: str, *, chunk_codepoints: int = 1 << 20):
    """分块扫描一条流（用**环境自己的** ``split_complete_prefix`` 处理跨块语句）。

    整条 20 MB 流一次性物化会同时占住"全部题对象 + 全部语句集合"；这里按块取用，
    每块扫完立刻把题对象交还调用方（只留聚合量）。分块扫描与整条扫描的结果**逐项
    一致**（由单测钉住），位置一律是整条流上的绝对位置。
    """
    chain = _is_chain_scanner(scanner)
    method = scanner.tasks_in if chain else scanner.problems_in
    cursor = 0
    length = len(text)
    carry = ""
    index = 0
    while cursor < length:
        block = text[cursor:cursor + chunk_codepoints]
        block_start = cursor
        cursor += len(block)
        # 上一块的未完成尾部（全是"算式字符"）与这一块**拼起来**再切：
        # 只对 block 切会把上一块的 carry 整块丢掉（当 block 恰好全是算式字符时
        # "可安全前缀"是空的，新 carry 必须把旧的带上）。
        complete, tail = scanner.split_complete_prefix(carry + block)
        items = method(complete, start_index=index,
                       position_offset=block_start - len(carry))
        for item in items:
            yield item
        index = (items[-1].chain_index + 1 if (chain and items)
                 else index + len(items))
        carry = tail
    if carry:
        items = method(carry, start_index=index,
                       position_offset=length - len(carry))
        for item in items:
            yield item


def _read_digits_after(text: str, position: int) -> str | None:
    """读"=数字"里的数字。

    **按下标读，绝不 ``text[position:]`` 切整条流**：对 20 MB、上百万条语句的流，
    逐条切尾巴是 O(n²)，实测把一次材料复扫拖到 11 分钟以上（kill 前未跑完）。
    """
    if position >= len(text) or text[position] != "=":
        return None
    cursor = position + 1
    if cursor >= len(text) or text[cursor] not in DIGITS:
        return None
    start = cursor
    while cursor < len(text) and text[cursor] in DIGITS:
        cursor += 1
    digits = text[start:cursor]
    if len(digits) > 1 and digits.startswith("0"):
        return None  # "06" 这类前导零写法不是规范十进制：页面上没"印出答案"
    return digits


def _stream_facts(path: Path, *, family: str) -> dict[str, Any]:
    """一条流的材料事实（只读重扫；进程内缓存，同一次调用里不重复扫）。"""
    try:
        stat = path.stat()
        key = ("facts", str(path), family, stat.st_size, stat.st_mtime_ns)
    except OSError:  # pragma: no cover - 文件在扫描前消失
        key = ("facts", str(path), family, None, None)
    cached = _SCAN_CACHE.get(key)
    if cached is not None:
        return cached
    text = path.read_text(encoding="utf-8")
    scanner = _math_scanner(family=family)
    answers: collections.Counter = collections.Counter()
    statements: set[str] = set()
    printed = 0
    total = 0
    for unit in _iter_units(scanner, text):
        statement, answer, position = _unit_facts(scanner, unit, family=family)
        total += 1
        statements.add(statement)
        answers[answer] += 1
        if _read_digits_after(text, position) is not None:
            printed += 1
    facts = {
        "stream": str(path), "codepoints": len(text), "problems": total,
        "distinct_statements": len(statements),
        "statement_set_sha256": hashlib.sha256(
            "\n".join(sorted(statements)).encode("utf-8")).hexdigest(),
        "answers": answers, "printed": printed,
    }
    _SCAN_CACHE[key] = facts
    return facts


def _printed_answer_map(corpus: Path, *, family: str,
                        wanted: frozenset | None = None) -> dict[str, str]:
    """语料里**真印出来的**答案：语句 → 印出的数字（只读；只保留被问到的那几条）。

    照抄策略只能抄页面上印着的东西 ⇒ 这个映射逐条从文本流复算，**不调用环境侧
    规范答案**（那是 oracle 控制的活）。只用语料里真印出来的东西，所以材料不印
    答案时它必然是空映射——那正是"照抄结构性地无从产出"。
    """
    digest = ("*" if wanted is None else hashlib.sha256(
        "\n".join(sorted(wanted)).encode("utf-8")).hexdigest()[:16])
    mapping: dict[str, str] = {}
    for path in _corpus_streams(corpus):
        key = ("printed", str(path), family, digest)
        cached = _SCAN_CACHE.get(key)
        if cached is None:
            text = path.read_text(encoding="utf-8")
            scanner = _math_scanner(family=family)
            cached = {}
            for unit in _iter_units(scanner, text):
                statement, _, position = _unit_facts(scanner, unit, family=family)
                if wanted is not None and statement not in wanted:
                    continue
                digits = _read_digits_after(text, position)
                if digits is not None:
                    cached.setdefault(statement, digits)
            _SCAN_CACHE[key] = cached
        mapping.update(cached)
    return mapping


def corpus_facts(corpus: Path, *, family: str) -> dict[str, Any]:
    """语料侧事实（只读重扫）：答案直方图、是否印答案、题目数、是否拉平。"""
    sides: dict[str, Any] = {}
    for path in _corpus_streams(corpus):
        facts = _stream_facts(path, family=family)
        answers: collections.Counter = facts["answers"]
        total = facts["problems"]
        printed = facts["printed"]
        uniform = (len(set(answers.values())) <= 1) if answers else None
        sides[path.stem] = {
            "stream": str(path), "codepoints": facts["codepoints"],
            "problems": total,
            "distinct_statements": facts["distinct_statements"],
            "statement_set_sha256": facts["statement_set_sha256"],
            "answer_histogram": dict(sorted(answers.items())),
            "distinct_answer_symbols": len(answers),
            "answer_marginal_uniform": uniform,
            "max_deviation_from_uniform": (
                (max(answers.values()) / sum(answers.values()) - 1.0 / len(answers))
                if answers else None),
            "printed_answer_share": (printed / total) if total else None,
            "acceptance": {
                "answers_printed": bool(printed),
                "answer_distribution_flattened": uniform,
                "verdict": ("ACCEPTED_FOR_COPY_CLAIM" if printed and uniform
                            else ("ACCEPTED_FOR_COMPUTE_CLAIM" if uniform
                                  else "REJECTED_PRIOR_BUYS_POINTS")),
            },
        }
    return {
        "corpus": str(corpus), "family": family, "sides": sides,
        "declaration": ("材料验收：①答案分布是否被拉平（等频 ⇒ 恒定符号策略期望 = "
                        "1/符号数，频率先验买不到分）；②是否印答案（印答案 ⇒ 这份"
                        "材料只能测'抄'，不能测'算'）；③两侧题目实例零重叠由构建"
                        "清单声明，本尺子只复扫答案分布与语句集合（语句集合以"
                        "statement_set_sha256 报出，可跨侧比对）"),
    }


# ---------------------------------------------------------------------------
# 阳性对照（只读模拟：照抄 / 目标答案可读化）
# ---------------------------------------------------------------------------
def _apply_control(rows: Sequence[JudgedEvent], *, mode: str,
                   printed: dict[str, str] | None) -> tuple[list[JudgedEvent], dict]:
    simulated: list[JudgedEvent] = []
    missing = 0
    for row in rows:
        if mode == "copy":
            target = (printed or {}).get(row.statement or "")
            if not target:
                missing += 1
                simulated.append(dataclasses.replace(
                    row, produced="", produced_symbol="", well_formed=False,
                    complete_length=False, correct=False, whole_correct=False))
                continue
            correct = row.answer is not None and target == row.answer
            simulated.append(dataclasses.replace(
                row, produced=target, produced_symbol=target[:1], well_formed=True,
                complete_length=(row.answer is not None
                                 and len(target) == len(row.answer)),
                correct=correct, whole_correct=correct))
        else:  # oracle：把目标答案人工置成可读形式
            if row.answer is None:
                simulated.append(dataclasses.replace(
                    row, produced="", produced_symbol="", well_formed=False,
                    complete_length=False, correct=False, whole_correct=False))
                continue
            simulated.append(dataclasses.replace(
                row, produced=row.answer, produced_symbol=row.answer[:1],
                well_formed=True, complete_length=True, correct=True,
                whole_correct=(row.whole_correct if row.family == "chain" else True)))
    meta = {"events_without_printed_answer": missing} if mode == "copy" else {
        "rule": "产出 = 环境自己的规范答案（目标答案人工置成可读形式）"}
    return simulated, meta


def positive_control(rows: Sequence[JudgedEvent], *, corpus: Path | None,
                     seed: int, permutations: int, bootstrap: int,
                     alpha: float, power: float) -> dict[str, Any]:
    """只读阳性对照：验证一等判据会亮（不跑真机、不写任何状态）。"""
    result: dict[str, Any] = {
        "declaration": ("对照的产出是**只读语料算出来的模拟产出**；"
                        "对照不亮 ⇒ 一等判据在该材料上无效，报告必须自己判自己无效"),
        "controls": {}, "by_family": {},
    }
    families = sorted({row.family for row in rows if row.family != "other"})
    for family in families:
        family_rows = [row for row in rows if row.family == family]
        for mode in ("copy", "oracle"):
            if mode == "copy" and corpus is None:
                result["controls"][f"{family}:copy"] = {
                    "available": False,
                    "reason": "没有给语料；照抄策略需要知道材料里印了什么",
                    "criterion_lit": False,
                    "dark_reason": "no-corpus-given"}
                continue
            printed = (_printed_answer_map(
                corpus, family=family,
                wanted=frozenset(row.statement for row in family_rows
                                 if row.statement))
                if mode == "copy" and corpus is not None else None)
            simulated, meta = _apply_control(family_rows, mode=mode,
                                             printed=printed)
            block = analyze_side_family(
                simulated, label=f"control-{mode}:{family}", seed=seed,
                permutations=permutations, bootstrap=bootstrap, alpha=alpha,
                power=power)
            per_event_verdict = block["null_model"]["verdict"]
            per_problem_verdict = block["null_model_per_problem"]["verdict"]
            lit = ((per_event_verdict == "ABOVE_BASELINE"
                    or per_problem_verdict == "ABOVE_BASELINE")
                   and block["input_dependence"]["verdict"] == "LIT")
            entry = {
                "meta": meta,
                "per_event_production_rate": block["rates"][
                    DENOMINATOR_JUDGED_PRODUCTIONS]["rate"],
                "per_problem_first_attempt_rate": block["rates"][
                    DENOMINATOR_DISTINCT_PROBLEMS]["rate"],
                "null_max_of_two_baselines": block["null_model"][
                    "max_of_two_baselines"],
                "clustered_permutation_p": block["null_model"][
                    "clustered_permutation_p"],
                "accuracy_verdict_per_event": per_event_verdict,
                "accuracy_verdict_per_problem": per_problem_verdict,
                "input_dependence_verdict": block["input_dependence"]["verdict"],
                "input_dependence_p": block["input_dependence"]["p_value"],
                "observed_majority_share": block["input_dependence"][
                    "observed_majority_share"],
                "null_majority_share_mean": (
                    block["input_dependence"]["null_majority_share"] or {}).get(
                        "null_mean"),
                "proximity_control": block["input_dependence"]["proximity_control"],
                "criterion_lit": lit,
            }
            if mode == "copy":
                entry["material_prints_answers"] = bool(printed)
                if not printed:
                    entry["dark_reason"] = (
                        "materials-print-no-answers（照抄策略在这份材料上结构性地"
                        "无从产出，控制不亮是材料属性，不是判据失效）")
            result["controls"][f"{family}:{mode}"] = entry
        modes = [result["controls"].get(f"{family}:{mode}", {})
                 for mode in ("copy", "oracle")]
        lit_modes = [entry.get("mode", mode) for entry, mode in zip(modes,
                                                                   ("copy", "oracle"))
                     if entry.get("criterion_lit")]
        result["by_family"][family] = {
            "lit_controls": lit_modes,
            "input_dependence_valid": bool(lit_modes),
            "verdict": "VALIDATED" if lit_modes else "INVALID_NO_CONTROL_LIT",
        }
    result["any_control_lit"] = any(
        entry.get("criterion_lit") for entry in result["controls"].values())
    return result


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def _legacy_rates(rows: Sequence[JudgedEvent]) -> dict[str, Any]:
    """旧文档里"判定率"曾经用过的两种分母，原样并列出（第 7 条教训）。"""
    verified = sum(1 for row in rows if row.status == "VERIFIED")
    failed = sum(1 for row in rows if row.status == "FAILED")
    inconclusive = sum(1 for row in rows if row.status == "INCONCLUSIVE")
    total = len(rows)
    return {
        "verified": verified, "failed": failed, "inconclusive": inconclusive,
        "verified_over_all_verifier_events": (verified / total) if total else None,
        "verified_over_verified_plus_failed": (
            verified / (verified + failed)) if (verified + failed) else None,
        "declaration": ("两种旧分母：V/全部判定事件（含 stall 与 INCONCLUSIVE）与 "
                        "V/(V+F)（'答了就答对'，把丢判定整块扔掉）。"
                        "本协议的判据用按题口径；这两个只作对照"),
    }


def _report_row(side_block: dict[str, Any], family_block: dict[str, Any]
                ) -> dict[str, Any]:
    """必报字段的**平表**（协议第一节那条'必须报出'的清单，一处给全）。"""
    rates = family_block["rates"]
    null_event = family_block["null_model"]
    null_problem = family_block["null_model_per_problem"]
    return {
        # 分析单元
        "verifier_events_total": side_block["verifier_events"],
        "judged_productions": rates[DENOMINATOR_JUDGED_PRODUCTIONS]["denominator"],
        "distinct_problems": family_block["denominators"][
            DENOMINATOR_DISTINCT_PROBLEMS],
        "repeat_max": family_block["content_identity"]["repeat_max"],
        "repeat_mean": family_block["content_identity"]["repeat_mean"],
        "repeat_multiplicity_histogram": family_block["content_identity"][
            "repeat_multiplicity_histogram"],
        "sum_of_repeats_equals_judged_productions": family_block[
            "content_identity"]["sum_of_repeats_equals_judged_productions"],
        # 率（三种分母强制并列）
        "rate_all_verifier_events": rates[DENOMINATOR_ALL_EVENTS]["rate"],
        "rate_all_verifier_events_scope": "本族事件（不是整侧）",
        "legacy_rates_of_side": side_block.get("legacy_rates"),
        "rate_per_event": rates[DENOMINATOR_JUDGED_PRODUCTIONS]["rate"],
        "rate_per_problem_first_attempt": rates[
            DENOMINATOR_DISTINCT_PROBLEMS]["rate"],
        "rate_per_problem_any_attempt": rates[
            "per_problem_any_attempt_rate"]["rate"],
        "well_formed_production_rate": rates[
            "well_formed_production_rate"]["rate"],
        "correct_given_well_formed": rates["correct_given_well_formed"]["rate"],
        # 零假设（同侧同批复算，取较大者）
        "baseline_constant_top_symbol": null_event[
            "constant_top_symbol"].get("hit_rate"),
        "baseline_marginal_independent": null_event[
            "marginal_independent"].get("expectation"),
        "baseline_max": null_event["max_of_two_baselines"],
        "permutation_p_per_event": null_event["clustered_permutation_p"],
        "verdict_per_event": null_event["verdict"],
        "permutation_p_per_problem": null_problem["clustered_permutation_p"],
        "verdict_per_problem": null_problem["verdict"],
        "verdict_headline": null_problem["verdict"],
        # 一等判据
        "input_dependence_verdict": family_block["input_dependence"]["verdict"],
        "input_dependence_p": family_block["input_dependence"]["p_value"],
        "same_problem_pair_agreement": family_block["input_dependence"][
            "proximity_control"]["same_problem_agreement"],
        "lag_matched_control_agreement": family_block["input_dependence"][
            "proximity_control"]["lag_matched_expected_agreement"],
        # 判失归侧
        "stall_share_of_side_verifier_events": side_block[
            "stall_share_of_side_verifier_events"],
        "empty_production_events": family_block["loss_attribution"][
            "empty_production_events"],
        # 功效
        "minimum_detectable_effect": family_block["power"].get(
            "minimum_detectable_effect"),
        "required_problems_for_2x_baseline": family_block["power"].get(
            "required_problems_for_2_0x_baseline"),
    }


def measure_group(name: str, root: Path, *, corpus: Path | None,
                  cadence_seconds: float | None, seed: int, permutations: int,
                  bootstrap: int, alpha: float, power: float,
                  declarations: dict[str, Any], controls: bool) -> dict[str, Any]:
    loaded = load_root(root)
    rows, attribution = build_judged(loaded)
    sides = [side for side in sorted({row.side for row in rows})
             if side != "unattributed"]
    families = sorted({row.family for row in rows if row.family != "other"})
    by_side: dict[str, Any] = {}
    for side in sides + ["all"]:
        side_rows = rows if side == "all" else [row for row in rows
                                                if row.side == side]
        stalls = sum(1 for row in side_rows
                     if row.reason_code in STALL_REASON_CODES)
        block: dict[str, Any] = {
            "side": side, "verifier_events": len(side_rows),
            "verdicts": dict(sorted(collections.Counter(
                row.status for row in side_rows).items())),
            "stall_events": stalls,
            "stall_share_of_side_verifier_events": (stalls / len(side_rows))
            if side_rows else None,
            "legacy_rates": _legacy_rates(side_rows),
            "families": {},
        }
        for family in families:
            family_rows = [row for row in side_rows if row.family == family]
            block["families"][family] = analyze_side_family(
                family_rows, label=f"{side}:{family}", seed=seed,
                permutations=permutations, bootstrap=bootstrap, alpha=alpha,
                power=power)
        by_side[side] = block
    group: dict[str, Any] = {
        "name": name, "root": str(root), "declarations": declarations,
        "event_counts": dict(sorted(collections.Counter(
            event.source for event in loaded["events"]).items())),
        "side_attribution": attribution, "by_side": by_side,
        "timing": timing_block(loaded, cadence_seconds=cadence_seconds),
        "report_table": {
            f"{side}:{family}": _report_row(by_side[side], family_block)
            for side, block in by_side.items()
            for family, family_block in block["families"].items()},
        "silent_loss_check": {
            "all_side_stall_share": by_side["all"][
                "stall_share_of_side_verifier_events"],
            "per_side_numbers_reported": {
                side: by_side[side]["stall_share_of_side_verifier_events"]
                for side in sides},
            "status": ("PASS" if by_side["all"][
                "stall_share_of_side_verifier_events"] is None
                or by_side["all"]["stall_share_of_side_verifier_events"] < 0.20
                or sides else "VIOLATED"),
            "declaration": ("协议禁止在静默丢掉 20%+ 事件的总体上报侧别数字；"
                            "本尺子总是并列报出每侧的判失占比"),
        },
    }
    if corpus is not None:
        group["material"] = {family: corpus_facts(corpus, family=family)
                             for family in families}
    if controls:
        group["positive_control"] = positive_control(
            rows, corpus=corpus, seed=seed + 7, permutations=permutations,
            bootstrap=bootstrap, alpha=alpha, power=power)
        # 判据有效性以 **oracle 控制**为准（协议第四节）：材料不印答案时 copy 控制
        # 结构性不亮，那是材料属性；oracle 不亮才是判据在该题族上失效。
        lit_oracle = {
            family: (group["positive_control"]["controls"].get(
                f"{family}:oracle", {}) or {}).get("criterion_lit")
            for family in group["positive_control"]["by_family"]}
        for side, block in group["by_side"].items():
            for family, family_block in block["families"].items():
                family_block["input_dependence"]["positive_control_verdict"] = (
                    group["positive_control"]["by_family"].get(family, {}).get(
                        "verdict", "NOT_ATTEMPTED"))
                family_block["input_dependence"]["criterion_valid_on_material"] = (
                    bool(lit_oracle.get(family)))
    return group


def _identity(argv: Sequence[str], roots: dict[str, str], corpora: dict[str, str],
              declarations: dict[str, Any], wrote_files: list[str], *,
              seed: int, permutations: int, bootstrap: int, alpha: float,
              power: float, wall_start: int | None,
              wall_end: int | None) -> dict[str, Any]:
    path = Path(__file__).resolve()
    return {
        "protocol_version": PROTOCOL_VERSION, "script": SCRIPT,
        "script_path": str(path), "script_sha256": _sha256_file(path),
        "script_git": _git_tracking(path), "argv": list(argv),
        "cwd": os.getcwd(), "data_roots": roots, "corpora": corpora,
        "run_declarations": declarations, "wall_start_ns": wall_start,
        "wall_end_ns": wall_end,
        "wall_span_seconds": ((wall_end - wall_start) / 1e9
                              if wall_start is not None and wall_end is not None
                              and wall_end >= wall_start else None),
        "read_only": True,
        "read_only_scope": ("不写任何数据根、不改任何状态；唯一写入是调用方显式"
                            "给出的 --out（落在数据根内则拒绝）"),
        "wrote_files": wrote_files,
        "seed": seed, "permutations": permutations, "cluster_bootstrap": bootstrap,
        "alpha": alpha, "power": power,
        "declarations": {
            "this_report_is_read_only": True, "is_acceptance_evidence": False,
            "task_learning_verified": False,
            "criteria_declared_before_reading_data": True,
            "no_hardcoded_chance_rate": True,
            "baselines_recomputed_on_same_side_same_batch": True,
            "analysis_unit": "题目内容身份（不是含扫描序号的 chain_id/problem_id）",
            "input_dependence_is_first_class": True,
            "stall_attribution_required": True,
            "time_base": "wall_time_ns",
        },
    }


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=SCRIPT, description="测量协议 v1 的只读实现（不写数据根、不改状态）")
    parser.add_argument("--root", action="append", default=[],
                        metavar="[NAME=]PATH", help="数据根（可重复）")
    parser.add_argument("--corpus", action="append", default=[],
                        metavar="[NAME=]PATH",
                        help="可选语料目录或文本文件（材料验收 + 阳性对照）")
    parser.add_argument("--cadence-seconds", type=float, default=None,
                        help="这次运行声明的阅读节奏（秒）")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--window-codepoints", type=int, default=None)
    parser.add_argument("--advance-codepoints", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    parser.add_argument("--cluster-bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--power", type=float, default=DEFAULT_POWER)
    parser.add_argument("--no-controls", action="store_true",
                        help="跳过阳性对照（默认跑）")
    parser.add_argument("--strict-timing", action="store_true",
                        help="时间断言不过时以退出码 3 报错（默认只拒绝周期结论）")
    parser.add_argument("--out", type=Path, default=None,
                        help="写 JSON 到该路径（默认只写 stdout）")
    return parser.parse_args(list(argv))


def _split_entries(entries: Sequence[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for entry in entries:
        name, separator, path = entry.rpartition("=")
        if not separator:
            name, path = Path(entry).name, entry
        result[name] = path
    return result


def main(argv: Sequence[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else list(argv)
    args = _parse_args(arguments)
    roots = _split_entries(args.root)
    if not roots:
        raise SystemExit(f"{SCRIPT}: 至少要给一个 --root")
    corpora = _split_entries(args.corpus)
    declarations = {
        "steps": args.steps, "window_codepoints": args.window_codepoints,
        "advance_codepoints": args.advance_codepoints,
        "read_cadence_seconds": args.cadence_seconds,
        "note": ("运行参数由调用方如实转述（它们不在数据根里）；缺失就记 null，"
                 "绝不用缺省值假装知道"),
    }
    if args.out is not None:
        resolved_out = Path(args.out).resolve()
        for path in roots.values():
            try:
                resolved_out.relative_to(Path(path).resolve())
            except ValueError:
                continue
            raise SystemExit(f"{SCRIPT}: 拒绝把产物写进数据根之内：{args.out}")

    wall_start: int | None = None
    wall_end: int | None = None
    groups: dict[str, Any] = {}
    for name, path in roots.items():
        corpus = Path(corpora[name]) if name in corpora else (
            Path(next(iter(corpora.values()))) if len(corpora) == 1 else None)
        group = measure_group(
            name, Path(path), corpus=corpus,
            cadence_seconds=args.cadence_seconds, seed=args.seed,
            permutations=args.permutations, bootstrap=args.cluster_bootstrap,
            alpha=args.alpha, power=args.power, declarations=declarations,
            controls=not args.no_controls)
        groups[name] = group
        loaded = load_root(Path(path))
        if loaded["events"]:
            first = loaded["events"][0].wall_ns
            last = loaded["events"][-1].wall_ns
            wall_start = first if wall_start is None else min(wall_start, first)
            wall_end = last if wall_end is None else max(wall_end, last)

    wrote_files = [str(Path(args.out).resolve())] if args.out is not None else []
    # 自检：时间断言、阳性对照、静默丢事件——任一不过就**自己判自己无效**。
    timing_violations = [
        {"group": name, "assertion": assertion["id"]}
        for name, group in groups.items()
        for assertion in group["timing"]["assertions"]
        if assertion["status"] == "VIOLATED"]
    family_controls: dict[str, dict[str, Any]] = {}
    for name, group in groups.items():
        controls = group.get("positive_control", {}).get("by_family", {})
        for family, entry in controls.items():
            family_controls.setdefault(family, []).append(
                {"group": name, **entry})
    positive_control_validity = {
        family: {
            "validated_in_groups": [entry["group"] for entry in entries
                                    if entry["verdict"] == "VALIDATED"],
            "not_validated_in_groups": [entry["group"] for entry in entries
                                        if entry["verdict"] != "VALIDATED"],
            "verdict": ("VALIDATED" if any(entry["verdict"] == "VALIDATED"
                                           for entry in entries)
                        else "INVALID_NO_CONTROL_LIT"),
        }
        for family, entries in family_controls.items()}
    self_checks = {
        "timing_assertions": {
            "violated": timing_violations,
            "verdict": "PASS" if not timing_violations else "VIOLATED",
            "consequence": ("被拒的是**周期结论**（cycle_claim=REJECTED_...）；"
                            "原始观测照报，但不许据此说'周期是 X 秒'"),
        },
        "positive_control": {
            "by_family": positive_control_validity,
            "verdict": ("VALIDATED" if positive_control_validity
                        and all(entry["verdict"] == "VALIDATED"
                                for entry in positive_control_validity.values())
                        else "INVALID_NO_CONTROL_LIT"),
            "rule": ("一等判据在某题族上的阳性对照若全军不亮，该题族的"
                     "input_dependence 统计即在本报告里**自我判定无效**"),
        },
        "silent_loss": {
            group_name: group["silent_loss_check"]
            for group_name, group in groups.items()},
        "denominators": {
            "names": [DENOMINATOR_ALL_EVENTS, DENOMINATOR_JUDGED_PRODUCTIONS,
                      DENOMINATOR_DISTINCT_PROBLEMS],
            "declaration": ("'判定率'一词在旧文档里指三种分母；本报告强制三者并列，"
                            "headline 判据用按题口径（重复次数最少的那个）"),
        },
    }
    document = {
        "schema": SCHEMA,
        "artifact_identity": _identity(
            arguments, roots, corpora, declarations, wrote_files, seed=args.seed,
            permutations=args.permutations, bootstrap=args.cluster_bootstrap,
            alpha=args.alpha, power=args.power, wall_start=wall_start,
            wall_end=wall_end),
        "denominator_names": {
            DENOMINATOR_ALL_EVENTS: "全部判定事件（含 stall / 空产出）——旧口径",
            DENOMINATOR_JUDGED_PRODUCTIONS: "有题且产出了至少一个符号的判定事件——按次",
            DENOMINATOR_DISTINCT_PROBLEMS: "不同题目数（内容身份）——按题",
        },
        "self_checks": self_checks,
        "groups": groups,
    }
    text = json.dumps(document, ensure_ascii=False, indent=1)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)

    if args.strict_timing:
        for group in groups.values():
            for assertion in group["timing"]["assertions"]:
                if assertion["status"] == "VIOLATED":
                    print(f"{SCRIPT}: 时间断言不通过：{assertion['id']}",
                          file=sys.stderr)
                    return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
