# -*- coding: utf-8 -*-
"""任务分代跟踪（D3 §5 / S11）：轮次 → 语义距离 → BOCPD 变点 → 重置指令。
语义距离由外部提供 distance_fn(prev_text, curr_text)（27B 嵌入余弦由 T6 接入；
此处不发明默认语义，必须显式传入）。
检测到变点后，归档执行走 memory.reset（已建），结论由调用方提供。
"""
from bocpd import ChangeDetector


class TaskSession:
    """一个任务分代：task_id + 轮次计数 + BOCPD 检测器。"""

    def __init__(self, task_id, distance_fn, **bocpd_kwargs):
        if not task_id or not isinstance(task_id, str):
            raise ValueError("task_id 必须是非空字符串")
        if not callable(distance_fn):
            raise TypeError("distance_fn 必须可调用(prev_text, curr_text) -> float")
        self.task_id = task_id
        self._distance_fn = distance_fn
        self._detector = ChangeDetector(**bocpd_kwargs)
        self._prev_text = None
        self._turn = 0
        self._fired = False
        self._fire_turn = None
        self._last = None

    @property
    def turn(self):
        return self._turn

    @property
    def fired(self):
        return self._fired

    def advance(self, task_text):
        """推进一步。首轮无距离（vendor 首帧跳过先例），不喂检测器。"""
        if not isinstance(task_text, str):
            raise ValueError("task_text 必须是字符串")
        self._turn += 1
        if self._prev_text is None:
            self._prev_text = task_text
            self._last = {"turn": self._turn, "distance": None,
                          "cp_posterior": None, "changepoint": False,
                          "skipped": True}
            return dict(self._last)
        distance = self._distance_fn(self._prev_text, task_text)
        self._prev_text = task_text
        r = self._detector.observe(distance)
        if r["changepoint"] and not self._fired:
            self._fired = True
            self._fire_turn = self._turn
        self._last = {"turn": self._turn, "distance": r["signal"],
                      "cp_posterior": r["cp_posterior"],
                      "changepoint": r["changepoint"],
                      "skipped": r["skipped"]}
        return dict(self._last)

    def reset_info(self):
        return {"task_id": self.task_id, "turns": self._turn,
                "fired": self._fired, "fire_turn": self._fire_turn,
                "last": dict(self._last) if self._last else None}

    def maybe_reset(self, l3_db=None, l2_db=None, conclusions=None,
                    schemas=None, reason="", reset_fn=None):
        """触发过则执行归档，否则原样返回未触发。reset_fn 由调用方注入
        （缺省尝试 memory.reset；跨目录不硬 import，层间零耦合）。"""
        fn = reset_fn
        if fn is None:
            try:
                from memory.reset import reset as fn
            except ImportError:
                raise RuntimeError("reset 未接入")
        return fn(l3_db, l2_db, conclusions, schemas,
                         fired=self._fired,
                         reason=reason or ("BOCPD 变点@轮%s" % self._fire_turn
                                           if self._fired else ""))

    def new_generation(self, task_id):
        """开新分代：计数器与检测器重置（旧分代先归档由调用方负责）。"""
        if not task_id or not isinstance(task_id, str):
            raise ValueError("task_id 必须是非空字符串")
        self.task_id = task_id
        self._detector = ChangeDetector()
        self._prev_text = None
        self._turn = 0
        self._fired = False
        self._fire_turn = None
        self._last = None
