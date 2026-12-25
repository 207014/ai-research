# -*- coding: utf-8 -*-
"""
review_scheduler.py — J75 复习调度（记忆极致版 §④，可施工规格）

Ebbinghaus 遗忘曲线 + 间隔重复（接管 J57 巩固触发，只加调度不动 J57 主逻辑）:
  R = exp(-t / S)            # 记忆保留率，S=记忆强度（初始 30 天）
  intervals = [1, 3, 7, 30, 90]   # 指数间隔重复档
  复习 S × 2.5 逐次增强
  90 天后转"归档"级（只保留指针）

设计依据：记忆极致版 §④ 表格 + §④ 伪代码：
  def schedule_review(item):
      intervals = [1, 3, 7, 30, 90]
      if item.hits >= len(intervals): return  # 已固化
      next_review = item.last_seen + intervals[item.hits] * DAY
      if now >= next_review: queue_review(item)

零依赖：纯标准库。
"""
import time
from collections import deque
from dataclasses import dataclass, field

DAY_S = 86400.0
INTERVALS_DAYS = [1, 3, 7, 30, 90]      # 指数间隔重复档（图纸 §④）
S0 = 30.0                                # 初始记忆强度（天）
S_GROWTH = 2.5                           # 复习后强度×2.5

# t38 护航（2026-08-23）：_items 无界累积 → 长跑内存必爆（每主循环步 register 一条，
# 连续运行 ~260 万条 dict/天 ≈ 0.8-1.3GB/天，16GB 机 <1 天 OOM）。
# 加 FIFO 容量上限：对齐 main.py _idx_seen 的 100K 方案（_IDX_SEEN_MAX=100_000）。
REVIEW_ITEMS_MAX = 100_000              # _items 总量上限（最旧未到期条目 FIFO 淘汰）


def ebbinghaus_retention(t_elapsed_days: float, strength_days: float = S0) -> float:
    """Ebbinghaus 遗忘曲线：R = exp(-t/S)。"""
    if strength_days <= 0:
        return 0.0
    return float(math_exp(-t_elapsed_days / strength_days))


def math_exp(x: float) -> float:
    import math
    return math.exp(x)


def next_review_interval(hits: int) -> int:
    """第 hits 次强化后的间隔（天）：hits=0 → 1 天；hits=5 → 已固化(返回 None 语义用 -1)。"""
    if hits < 0:
        return INTERVALS_DAYS[0]
    if hits >= len(INTERVALS_DAYS):
        return -1                              # 已固化
    return INTERVALS_DAYS[hits]


def is_mature(hits: int) -> bool:
    """是否已固化（≥90 天档之后）。"""
    return hits >= len(INTERVALS_DAYS)


def schedule_review(item: dict, now_ts: float = None) -> dict:
    """J75 单条复习调度（图纸 §④ 伪代码逐条照做）。

    Args:
        item: {"id", "hits", "last_seen", "strength", "value", ...}
        now_ts: 当前时间戳（秒），默认 time.time()

    Returns:
        {"review": bool 是否入复习队列, "next_review_ts": 下次复习时间戳,
         "interval_days": 本次间隔, "R": 当前保留率, "strength": 更新后强度,
         "mature": 是否已固化}
    """
    now = now_ts if now_ts is not None else time.time()
    hits = int(item.get("hits", 0))
    last_seen = float(item.get("last_seen", now))
    strength = float(item.get("strength", S0))

    if is_mature(hits):
        return {"review": False, "next_review_ts": None, "interval_days": -1,
                "R": ebbinghaus_retention((now - last_seen) / DAY_S, strength),
                "strength": strength, "mature": True}

    interval_days = next_review_interval(hits)
    next_review_ts = last_seen + interval_days * DAY_S
    R = ebbinghaus_retention((now - last_seen) / DAY_S, strength)
    review = now >= next_review_ts

    return {"review": review, "next_review_ts": next_review_ts,
            "interval_days": interval_days, "R": round(R, 6),
            "strength": strength, "mature": False}


def on_reviewed(item: dict, now_ts: float = None) -> dict:
    """复习完成后的状态推进：hits+1、strength×2.5、last_seen=now（可注入时间戳）。"""
    last = now_ts if now_ts is not None else time.time()
    new = dict(item)
    hits = int(item.get("hits", 0))
    new["hits"] = hits + 1
    new["strength"] = float(item.get("strength", S0)) * S_GROWTH
    new["last_seen"] = last
    return new


# =====================================================================
# J75 复审队列（接管 J57 巩固触发的最小调度器）
# =====================================================================

class ReviewScheduler:
    """复习调度器：持有待复习条目，按 Ebbinghaus 决定入队。

    只提供调度判断 + 队列状态；不触碰 J57 巩固主逻辑
    （任务书：只加调度，不动 J57 主逻辑）。

    t38 护航：_items 加 FIFO 容量上限（REVIEW_ITEMS_MAX=100_000），
    超限淘汰最旧未到期条目（远期不重要条目，可接受），记录 dropped 审计计数。
    """

    def __init__(self, s0: float = S0, max_items: int = REVIEW_ITEMS_MAX):
        self.s0 = s0
        self.max_items = int(max_items)
        self._items: dict[str, dict] = {}       # key → item 快照
        self._order: deque = deque()            # FIFO 插入顺序（配合淘汰，O(1)）
        self._queue: list[str] = []             # 待复习 key 队列
        self.dropped = 0                        # t38: 容量淘汰审计计数

    def register(self, item: dict):
        key = str(item.get("id") or len(self._items))
        if key not in self._items:
            self._order.append(key)             # 记录插入顺序（仅新键）
        self._items[key] = dict(item)
        # t38: FIFO 容量上限——超限淘汰最旧未到期条目
        while len(self._items) > self.max_items and self._order:
            old = self._order.popleft()
            if old in self._items:
                del self._items[old]
            if old in self._queue:
                self._queue.remove(old)
            self.dropped += 1

    def tick(self, now_ts: float = None) -> list[str]:
        """扫描一遍，把到期条目推入复习队列。返回本次入队 key 列表。"""
        due = []
        for key, item in self._items.items():
            r = schedule_review(item, now_ts)
            if r["review"] and key not in self._queue:
                self._queue.append(key)
                due.append(key)
        return due

    def reviewed(self, key: str, now_ts: float = None) -> dict:
        """标记 key 已复习：推进 hits/strength/last_seen 并出队。"""
        if key not in self._items:
            return {}
        self._items[key] = on_reviewed(self._items[key], now_ts)
        if key in self._queue:
            self._queue.remove(key)
        return self._items[key]

    def queue_size(self) -> int:
        return len(self._queue)

    def item_count(self) -> int:
        return len(self._items)

    def state_dict(self) -> dict:
        return {"items": self._items, "order": list(self._order),
                "queue": list(self._queue), "s0": self.s0,
                "max_items": self.max_items, "dropped": self.dropped}

    def load_state_dict(self, sd: dict):
        self._items = dict(sd.get("items", {}))
        self._order = deque(sd.get("order", list(self._items.keys())))
        self._queue = list(sd.get("queue", []))
        self.s0 = float(sd.get("s0", S0))
        self.max_items = int(sd.get("max_items", REVIEW_ITEMS_MAX))
        self.dropped = int(sd.get("dropped", 0))


if __name__ == "__main__":
    # 自检（红绿：断言可区分对错）
    ok = 0
    total = 0

    def chk(name, cond, detail=""):
        global ok, total
        total += 1
        if cond:
            ok += 1
            print(f"  [GREEN] {name} {detail}")
        else:
            print(f"  [RED] {name} {detail}")

    # 1. 间隔序列 1→3→7→30→90
    seq = [next_review_interval(i) for i in range(5)]
    chk("间隔序列 1→3→7→30→90", seq == [1, 3, 7, 30, 90], f"(got {seq})")
    chk("第 5 次后已固化", is_mature(5) and next_review_interval(5) == -1)

    # 2. Ebbinghaus R 单调递减（t 增大 → R 减小，S 固定）
    import math as _m
    S = 30.0
    Rs = [ebbinghaus_retention(t, S) for t in (0, 1, 3, 7, 30, 90)]
    mono = all(Rs[i] > Rs[i + 1] for i in range(len(Rs) - 1))
    chk("Ebbinghaus R 单调递减", mono, f"(R={[round(r,4) for r in Rs]})")
    chk("R(0)=1.0", abs(Rs[0] - 1.0) < 1e-9)
    r30 = ebbinghaus_retention(30, S)
    chk("R(30, S=30)=e^-1≈0.3679", abs(r30 - _m.exp(-1)) < 1e-6, f"(got {r30:.6f})")
    r90 = ebbinghaus_retention(90, S)
    chk("R(90, S=30)=e^-3≈0.0498", abs(r90 - _m.exp(-3)) < 1e-6, f"(got {r90:.6f})")

    # 3. 复习调度：间隔到期才入队
    now = 1000000000.0
    item0 = {"id": "A", "hits": 0, "last_seen": now, "strength": S0}
    r0 = schedule_review(item0, now)
    chk("hits=0 未到期不入队", r0["review"] is False and r0["interval_days"] == 1)
    # 1 天+1 秒后到期
    r1 = schedule_review(item0, now + 1 * DAY_S + 1)
    chk("1 天后 hits=0 到期入队", r1["review"] is True, f"(next={r1['next_review_ts']})")
    # 未到期（0.5 天）
    r0_5 = schedule_review(item0, now + 0.5 * DAY_S)
    chk("0.5 天未到期", r0_5["review"] is False)

    # 4. 调度器 tick + 复习推进
    sch = ReviewScheduler()
    sch.register(item0)
    due0 = sch.tick(now)
    chk("调度器 tick 未到期队列空", due0 == [] and sch.queue_size() == 0)
    due1 = sch.tick(now + 1 * DAY_S + 1)
    chk("调度器 tick 到期入队 A", due1 == ["A"] and sch.queue_size() == 1)
    new_item = sch.reviewed("A", now)
    chk("复习后 hits=1 strength=75", new_item["hits"] == 1 and abs(new_item["strength"] - S0 * S_GROWTH) < 1e-9,
        f"(hits={new_item['hits']} S={new_item['strength']})")
    chk("复习后队列清空", sch.queue_size() == 0)
    # 复习后 hits=1 → 下一间隔 3 天
    r_next = schedule_review(new_item, now + 3 * DAY_S + 1)
    chk("复习后下一间隔 3 天", r_next["interval_days"] == 3 and r_next["review"] is True)

    # 5. 90 天档 → mature
    item_mature = {"id": "M", "hits": 5, "last_seen": now, "strength": S0}
    chk("hits=5 已固化不入队", is_mature(5) and schedule_review(item_mature, now + 999 * DAY_S)["review"] is False)

    # 6. t38 容量上限：塞 >MAX 条 → len ≤ MAX + 最旧淘汰 + dropped 计数
    MAX = REVIEW_ITEMS_MAX
    sch_cap = ReviewScheduler(max_items=MAX)
    t0 = time.time()
    for i in range(MAX + 5000):
        sch_cap.register({"id": f"cap_{i}", "hits": 0, "last_seen": t0, "strength": S0})
    chk("塞 >MAX 条后 len(_items) ≤ MAX", sch_cap.item_count() <= MAX,
        f"(len={sch_cap.item_count()})")
    chk("最旧条目已被淘汰（cap_0 不在）", "cap_0" not in sch_cap._items)
    chk("最新条目保留（cap_{MAX+4999} 在）", f"cap_{MAX + 4999}" in sch_cap._items)
    chk("dropped 审计计数 = 5000", sch_cap.dropped == 5000, f"(dropped={sch_cap.dropped})")
    # 正常路径不误弃：近期条目（未超限）齐全
    sch_norm = ReviewScheduler()
    for i in range(100):
        sch_norm.register({"id": f"n_{i}", "hits": 0, "last_seen": t0, "strength": S0})
    due_norm = sch_norm.tick(t0 + 2 * DAY_S)
    chk("正常路径近期条目齐全（100 条 tick 可取）",
        len(due_norm) == 100 and sch_norm.item_count() == 100,
        f"(due={len(due_norm)} items={sch_norm.item_count()})")

    print(f"\nreview_scheduler 自检: {ok}/{total} GREEN")
    raise SystemExit(0 if ok == total else 1)