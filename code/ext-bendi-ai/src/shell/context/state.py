# -*- coding: utf-8 -*-
"""状态账本（D3§5 落地）：agent 跨轮自我同一性（目标/已做决定/未决问题/关键约束）。
与轨迹账本（verify/ledger.py）区分：轨迹账本是审计（每轮闸记录），状态账本是身份（每轮固定最前注入）。
更新全确定性（事件驱动），模型不写账本。
"""

GOAL_MAX = 1
DEC_MAX = 5
OPEN_MAX = 5
CON_MAX = 5
LINE_CHARS = 80
GOAL_CHARS = 200
BLOCK_TOKENS = 300  # 常驻块硬上限（超则先截 decisions 旧项，再截 open；goal 与表头永留）


def _firstline(s):
    parts = (s or "").split(chr(10))
    return parts[0].strip()[:LINE_CHARS] if parts else ""


def _est_tokens(text):
    return max(1, len(text or "") // 3)


class StateLedger:
    """唯一名字：状态账本。轨迹账本管审计，此账本管身份。"""

    def __init__(self, goal=""):
        self._goal = (goal or "").strip()[:GOAL_CHARS]
        self._decisions = []
        self._open = []
        self._constraints = []

    def note(self, rnd, verdict, code="", error=""):
        """每轮 verify 后记一笔（VERIFIED→decisions，其余→open）。调用方只传事件。"""
        if verdict == "VERIFIED":
            self._decisions.append("R" + str(rnd) + "过闸:" + _firstline(code))
            self._decisions = self._decisions[-DEC_MAX:]
        else:
            self._open.append("R" + str(rnd) + "未过:" + _firstline(error))
            self._open = self._open[-OPEN_MAX:]
        return self

    def add_constraint(self, text):
        """关键约束只由调用方显式写（模型不写账本）。"""
        t = (text or "").strip()[:LINE_CHARS]
        if t:
            self._constraints.append(t)
            self._constraints = self._constraints[-CON_MAX:]
        return self

    def render(self):
        """固定四段格式（空段写 无，不省略；4B 对固定格式最稳）。"""
        dec = list(self._decisions)
        opn = list(self._open)
        while dec or opn:
            txt = self._build(dec, opn)
            if _est_tokens(txt) <= BLOCK_TOKENS:
                return txt
            if dec:
                dec = dec[1:]
            else:
                opn = opn[1:]
        return self._build([], [])

    def _build(self, dec, opn):
        out = ["[STATE goal=" + self._goal + "]", "decisions:"]
        out += ["- " + d for d in dec] or ["(无)"]
        out.append("open:")
        out += ["- " + o for o in opn] or ["(无)"]
        out.append("constraints:")
        out += ["- " + c for c in self._constraints] or ["(无)"]
        return chr(10).join(out)

    def snapshot(self):
        """单测/审计用：当前内容只读快照。"""
        return {"goal": self._goal, "decisions": list(self._decisions),
                "open": list(self._open), "constraints": list(self._constraints)}
