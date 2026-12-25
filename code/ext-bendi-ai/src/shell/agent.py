# -*- coding: utf-8 -*-
"""主循环（D3 §3/§4 + S8 闭环的产品实现）：一条链把零件串起来。
生成 → 验证 → 失败则按（题面＋报错）捞记忆 → 改 → 再验证（最多 N 轮）。
每轮都进账本（gate.make_record + ledger.append_record），指纹即内容；
终局由 verify.scorer 判定（VERIFIED/FAILED/UNRESOLVED），无闸不认成功。
依赖只有既有零件：Brain（adapter）、L3+精排（memory）、闸1执行（verify.runner）、账本（verify.ledger）。
"""
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))  # .../src/shell
_SHELL = _HERE  # 2026-10-03 修：原 dirname(_HERE) 错一层，_ROOT 一路错成盘符根，path 里躺 C:\src 类垃圾
_ROOT = os.path.dirname(_SHELL)  # C:/bendiAI
for _p in (os.path.join(_SHELL, "verify"),
           os.path.join(_SHELL, "memory"),
           os.path.join(_SHELL, "context"),
           os.path.join(_SHELL, "govern"),
           os.path.join(_ROOT, "src", "adapter"),
           os.path.join(_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gate as GATE            # noqa: E402
import ledger as LEDGER        # noqa: E402
import runner as RUNNER        # noqa: E402
import scorer as SCORER        # noqa: E402
import retrieve as RETRIEVE    # noqa: E402
import l3_store as L3STORE        # noqa: E402
import l2_schema as L2SCHEMA      # noqa: E402
from context.state import StateLedger  # noqa: E402
import govern as GOVERN  # noqa: E402  # feedback 环用；检索主体仍走 l2_schema
from brain import GenerationResult  # noqa: E402

CODE_FENCE = re.compile(r"```(?:\w+)?\n(.*?)\n```", re.S)
SHELL_LINE = re.compile(r"(?m)^\s*(pip|npm|apt|git|curl|cd|python -m pip)\s+")
CODE_HEAD = re.compile(r"(?m)^\s*(def |class |function |const |let |var |import |from |async |#include|package )")
CODE_ONLY_RULE = ("Reply with the complete code only, inside one fenced code block."
                  " No prose, no shell commands, no explanation.")
_EXC_RE = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception)\b")


def error_digest(raw, limit=400):
    """喂给模型的报错摘要（唯一实现）：异常行优先＋前两个栈帧。

    2026-10-03 修：原为 raw[:400]，取的是 traceback 开头（文件路径/assert 行），
    真正的诊断（TypeError: ...）在末尾被截掉，模型看不到病灶只能原地打转。
    """
    text = (raw or "").strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    exc = ""
    for l in reversed(lines):
        if _EXC_RE.match(l):
            exc = l
            break
    if not exc:
        for l in reversed(lines):
            if "assert" in l.lower() or "error" in l.lower():
                exc = l
                break
    frames = [l for l in lines if l.startswith("File ")]
    parts = ([exc] if exc else []) + frames[:2]
    return (" | ".join(parts) if parts else text)[:limit]


def history_block(hist):
    """轮次历史块（记得干过什么）：verdict 轨迹＋报错演化；代码归 prev_block，此处只记结论（不重复）。"""
    rows = (hist or [])[-ROUNDS_KEPT:]
    if not rows:
        return ""
    lines = []
    for r in rows:
        lines.append("- R%d %s: %s" % (r.get("round", 0), r.get("verdict", "?"), (r.get("err") or "")[:200]))
    txt = chr(10).join(lines)
    if len(txt) > HIST_CHARS:
        txt = txt[-HIST_CHARS:]
    return chr(10) + chr(10) + "此前尝试（由近及远，只看结论，代码见上轮）：" + chr(10) + txt


def prev_block(code):
    """上轮代码块（轮次失忆的药）：截断上限，空则空串。"""
    c = (code or "").strip()
    if not c or c == "__NOT_CODE__":
        return ""
    return chr(10) + chr(10) + "上轮代码（在其基础上改，不要重写）：" + chr(10) + c[:PREV_CODE_CHARS]


MAX_ROUNDS = 4  # 砍链后补偿：与"3轮+1思考回退"同尝试次数，但每轮都不长考（用户指令：细想走外循环）
PREV_CODE_CHARS = 1500  # 重试携带上轮代码上限（预算初值；防 prompt 爆炸）
ROUNDS_KEPT = 3  # 轮次历史窗宽（初值）
HIST_CHARS = 1200  # 历史块上限（初值）
FALLBACK_MAX_TOKENS = 2048
SCHEMA_QUOTA = 1  # L2 图式独立配额（不占 L3 hints 名额）
TRIAL_MAX = 3  # 试用上限（与 PROMOTE_MIN_SUCCESS 对齐：全胜恰好够晋升）
TRIAL_QUOTA = 1  # 试用位独立配额
DEFAULT_HINTS = 3
PERSIST_KIND = "lesson"
PERSIST_MAX_CHARS = 2000  # 沉淀单条上限（防病态大代码淹库）
PERSIST_EVIDENCE_CHARS = 200  # 闸 raw 只取首行（定因，非全量日志）
NEAR_DUP_JACCARD = 0.9  # 写时近重线；依据 reports/jaccard-sweep.json（38 对零错分，间隔中点偏高；意译复述未覆盖，待生产复核）
LESSON_TASK = "Task:"
LESSON_SOLVED = "Solved with:"
LESSON_EVIDENCE = "Evidence:"


RULE_OPS = ("<=", ">=", "==")


def parse_rules(spec):
    """--rules 小断言语言唯一解析：逗号分隔，name<=N / name>=N / name==N / contains:子串 / absent:子串。非法条目抛 ValueError（早炸，不静默吞）。"""
    out = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if part.startswith("contains:"):
            out.append(("contains", part[len("contains:"):], None))
        elif part.startswith("absent:"):
            out.append(("absent", part[len("absent:"):], None))
        else:
            for op in RULE_OPS:
                if op in part:
                    name, num = part.split(op, 1)
                    out.append((op, name.strip(), int(num.strip())))
                    break
            else:
                raise ValueError("非法规则: " + part)
    return out


def check_rules(code, rules):
    """对候选代码数违例（正则字面计数，无阈值）：返回违例行，无违例返回 []。"""
    res = []
    text = code or ""
    for op, name, num in rules or []:
        if op in RULE_OPS:
            n = len(re.findall(re.escape(name), text))
            bad = (n > num if op == "<=" else n < num if op == ">=" else n != num)
            if bad:
                res.append("违反军规：%s 出现 %d 次，要求 %s%d" % (name, n, op, num))
        elif op == "contains":
            if name not in text:
                res.append("违反军规：缺少必须出现的 <%s>" % name)
        elif op == "absent":
            if name in text:
                res.append("违反军规：不应出现 <%s>" % name)
    return res


def build_lesson(task_text, code, evidence=""):
    """沉淀文本唯一构造器（格式由构造保证；Task/Solved/Evidence 三段，行头固定）。"""
    task = (task_text or "").strip()
    body = (code or "").strip()[:PERSIST_MAX_CHARS]
    first = ((evidence or "").split(chr(10))[0] or "").strip()
    ev = first[:PERSIST_EVIDENCE_CHARS]
    if not task or not body:
        return None
    return chr(10).join([LESSON_TASK, task, LESSON_SOLVED, body, LESSON_EVIDENCE, ev])


def parse_lesson(text):
    """读侧校验：三段齐全且 Task/Solved 非空才认；否则 None（拒收）。"""
    parts = (text or "").split(chr(10))
    try:
        i1 = parts.index(LESSON_TASK)
        i2 = parts.index(LESSON_SOLVED)
        i3 = parts.index(LESSON_EVIDENCE)
    except ValueError:
        return None
    if not (i1 < i2 < i3):
        return None
    task = chr(10).join(parts[i1 + 1:i2]).strip()
    solved = chr(10).join(parts[i2 + 1:i3]).strip()
    ev = chr(10).join(parts[i3 + 1:]).strip()
    if not task or not solved:
        return None
    return {"task": task, "solved": solved, "evidence": ev}


def extract_code(answer):
    """从模型回复里抽代码块（唯一定义；实验脚本亦用此实现）。"""
    m = CODE_FENCE.findall(answer or "")
    return m[0] if m else (answer or "")


def looks_like_code(code):
    c = (code or "").strip()
    if not c:
        return False
    if SHELL_LINE.search(c):
        return False
    return bool(CODE_HEAD.search(c))


class SolveResult:
    def __init__(self, code=None, verdict="UNRESOLVED", rounds=0, evidence=None,
                 hint_used=0, task_id=None, records=None, persisted=None, fell_back=False, schema_ids=None, trial_ids=None, fallback_note=""):
        self.code = code
        self.verdict = verdict
        self.rounds = rounds
        self.evidence = evidence
        self.hint_used = hint_used
        self.task_id = task_id
        self.records = records or []
        self.persisted = persisted or []  # 本次自动沉淀进 L3 的 fact id
        self.fell_back = bool(fell_back)
        self.fallback_note = fallback_note or ""
        self.schema_ids = list(schema_ids or [])  # 本轮注入的 L2 图式（审计/反馈用）
        self.trial_ids = list(trial_ids or [])

    def to_dict(self):
        return {"task_id": self.task_id, "verdict": self.verdict, "rounds": self.rounds,
                "hint_used": self.hint_used, "evidence": self.evidence,
                "code": self.code, "records": self.records, "persisted": self.persisted, "fell_back": self.fell_back, "schema_ids": self.schema_ids, "trial_ids": self.trial_ids, "fallback_note": self.fallback_note}


class TaskAgent:
    def __init__(self, brain, memory_db=None, db_path=None, verify_checks=None,
                 max_rounds=MAX_ROUNDS, hints=DEFAULT_HINTS, verbose=False,
                 code_suffix=".py", auto_persist=True, associate=False, think_fallback=False, think_require_memory=True, schema_db=None, schema_quota=SCHEMA_QUOTA, rules=""):  # 默认关：思维链 tokens 归零，细想走主循环内循环
        self.brain = brain
        self.memory_db = memory_db
        self.db_path = db_path
        self.verify_checks = verify_checks or []
        self.max_rounds = max_rounds
        self.hints = hints
        self.verbose = verbose
        self.code_suffix = code_suffix
        self.auto_persist = auto_persist
        self.associate = associate
        self.think_fallback = think_fallback
        self.think_require_memory = think_require_memory
        self._memory_fed = False  # 本轮是否喂过料（hints 或图式）；思考回退的前置门
        self.schema_db = schema_db
        self.rules = parse_rules(rules)
        self.schema_quota = schema_quota
        self._last_schema_ids = []
        self._last_trial_ids = []
        self._records = []
        self._last_drop_info = {"failed": 0, "ascii": 0, "like_only": 0}
        self._adopted_fail = 0
        self._rounds_hist = []
        self._last_hint_ids = []

    def _mark_provenance(self, hits):
        """恢复复验（D2 指纹语义落地）：hit.task_id 在账本有 VERIFIED 记录→proven 原样；否则前缀[未复验]。

        只标注不改分。无账本时全标未复验（外来经验天然未复验，诚实标注）。
        """
        if not hits:
            return hits
        out = []
        for h in hits:
            proven = False
            try:
                tid = h.get("task_id")
                if tid and self.db_path:
                    recs = LEDGER.list_by_task(self.db_path, tid)
                    proven = any(r.get("verdict") == "VERIFIED" for r in recs)
            except Exception:
                proven = False
            if proven:
                done = dict(h); done["proven"] = True
            else:
                done = dict(h); done["proven"] = False
                done["text"] = "[unverified] " + (h.get("text") or "")
            out.append(done)
        return out


    def _schemas_for(self, task_text):
        """图式先行（D3§16/§17）：active 独立配额＋candidate 试用位（上限内、前缀标记）。"""
        self._last_schema_ids = []
        self._last_trial_ids = []
        if not self.schema_db or self.schema_quota <= 0:
            return ""
        try:
            rows = L2SCHEMA.top_schemas(self.schema_db, task_kind=None,
                                        limit=self.schema_quota, status="active")
        except Exception:
            rows = []
        self._last_schema_ids = [r["id"] for r in rows]
        if rows:
            self._memory_fed = True
        parts = []
        if rows:
            parts.append(chr(10).join("- " + (r.get("title") or "") + ": " + (r.get("body") or "")
                                     for r in rows))
        cand = []
        try:
            allc = L2SCHEMA.top_schemas(self.schema_db, task_kind=None, limit=200, status="candidate")
            cand = [r for r in allc if (r.get("trials") or 0) < TRIAL_MAX][:TRIAL_QUOTA]
        except Exception:
            cand = []
        self._last_trial_ids = [r["id"] for r in cand]
        for r in cand:
            parts.append("[trial] - " + (r.get("title") or "") + ": " + (r.get("body") or ""))
        return chr(10).join(parts)


    def _hints_for(self, task_text, error_text=None):
        """三刀后形态（D3§13）：FAILED 排除注入；FTS 落地优先占配额，LIKE-only 补位标记；丢弃记 _last_drop_info。"""
        self._last_drop_info = {"failed": 0, "ascii": 0, "like_only": 0}
        self._last_hint_ids = []
        if not self.memory_db:
            return ""
        keys = [task_text]
        if error_text:
            keys.append(error_text)
        info = {}
        hits = RETRIEVE.retrieve(self.memory_db, keys, top_k=self.hints, stats=info)
        ascii_ok = [h for h in hits
                    if sum(1 for c in (h.get("text") or "") if ord(c) < 128) / max(len(h.get("text") or ""), 1) > 0.7]
        self._last_drop_info["ascii"] = len(hits) - len(ascii_ok)
        live = ascii_ok  # FAILED 已在 retrieve 源头排除（include_failed=False 默认），此处不再二次过滤
        self._last_drop_info["failed"] = info.get("failed_excluded", 0)
        grounded = [h for h in live if h.get("fts_hit")]
        sub = [h for h in live if not h.get("fts_hit")]
        take = grounded[:self.hints]
        fill = []
        if len(take) < self.hints and sub:
            fill = sub[:self.hints - len(take)] if take else sub[:1]
        for h in fill:
            d = dict(h)
            d["text"] = "[substring-only] " + (h.get("text") or "")
            take.append(d)
        self._last_drop_info["like_only"] = len(sub) - len(fill)
        assoc = []
        if self.associate and not grounded and take:
            try:
                seeds = [h.get("id") for h in take]
                for d in L3STORE.expand(self.memory_db, seeds):
                    c = dict(d)
                    c["text"] = "[associated] " + (d.get("text") or "")
                    assoc.append(c)
            except Exception:
                assoc = []  # 扩散失败=无联想，不崩主循环
        if not take and not assoc:
            return ""
        self._last_hint_ids = [h.get("id") for h in take]  # 归因只记精确位，联想位不记功
        if take:
            self._memory_fed = True
        take = take + assoc
        take = self._mark_provenance(take)
        return "\n".join("- " + h["text"] for h in take)

    def _ask(self, prompt, thinking=None, max_tokens=1024):
        # PromptRequest 的采样参数走 params 字典（2026-10-02 修：按 kwargs 传会 TypeError）
        from brain import PromptRequest
        params = {"max_tokens": max_tokens, "temperature": 0.0}
        if thinking is not None:
            params["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        res = self.brain.generate(PromptRequest(
            [{"role": "user", "content": prompt}], params=params))
        code = extract_code(getattr(res, "text", "") or "")
        if looks_like_code(code):
            return code
        res2 = self.brain.generate(PromptRequest(
            [{"role": "user", "content": prompt + "\n\n" + CODE_ONLY_RULE}],
            params=params))
        code2 = extract_code(getattr(res2, "text", "") or "")
        return code2 if looks_like_code(code2) else "__NOT_CODE__"

    def _verify(self, code, task_id):
        self._write_candidate(code)
        if code == "__NOT_CODE__":
            verdict, raw = "UNRESOLVED", "not-code: 模型输出不是代码"
        elif not self.verify_checks:
            verdict, raw = "UNRESOLVED", "未配置验证命令（无闸不认成功）"
        else:
            checks = [{"name": c["name"],
                       "argv": [a.replace("{code_file}", c["_code_file"]) for a in c["argv"]]}
                      for c in self.verify_checks]
            verdict, raw = RUNNER.run_gate1(checks)
        rec = GATE.make_record(
            task_id=task_id,
            fingerprint=GATE.fingerprint_of(code or ""),
            gate=1, verdict=verdict, raw_output=raw,
            producer="task-agent", candidate_id=code[:40])
        if self.db_path:
            LEDGER.append_record(self.db_path, rec)
        self._records.append(rec)
        if verdict == "VERIFIED" and self.memory_db:
            try:
                L3STORE.record_adopted(self.memory_db, self._last_hint_ids)
            except Exception:
                self._adopted_fail += 1  # 记账失败可见化（核查要求；主循环仍不崩）
        return verdict, raw

    def _write_candidate(self, code):
        # 2026-10-02 修：原先只建空文件，验证跑的是空壳（接线 bug，读代码发现）
        import tempfile
        for c in self.verify_checks or []:
            path = c.get("_code_file")
            if not path:
                fd, path = tempfile.mkstemp(suffix=self.code_suffix, prefix="bendi")
                os.close(fd)
                c["_code_file"] = path
            with open(path, "w", encoding="utf-8") as f:
                f.write(code or "")

    def solve(self, task_text, task_id=None):
        task_id = task_id or ("task-%s" % GATE.fingerprint_of(task_text)[:12])
        self._records = []
        self._rounds_hist = []
        state = StateLedger(goal=task_text)
        prompt = state.render() + chr(10) + chr(10) + task_text
        schema_block = self._schemas_for(task_text)
        if schema_block:
            prompt += "\n\nApproach (L2):\n" + schema_block
        hints = self._hints_for(task_text)
        if hints:
            prompt += "\n\nHints from memory:\n" + hints
        code = self._ask(prompt)
        verdict, raw = self._verify(code, task_id)
        rounds = 1
        hint_used = 1 if hints else 0
        state.note(1, verdict, code=code, error=raw)
        self._rounds_hist.append({"round": rounds, "verdict": verdict, "err": error_digest(raw)})
        self._rounds_hist = self._rounds_hist[-ROUNDS_KEPT:]
        while verdict != "VERIFIED" and rounds < self.max_rounds:
            rounds += 1
            err = error_digest(raw)
            for _v in check_rules(code, self.rules):
                err += chr(10) + _v
            h2 = self._hints_for(task_text, err)
            if h2:
                hint_used += 1
            p2 = state.render() + chr(10) + chr(10) + task_text + "\n\nPrevious error:\n" + err + history_block(self._rounds_hist) + prev_block(code)
            if schema_block:
                p2 += "\n\nApproach (L2):\n" + schema_block
            if h2:
                p2 += "\n\nHints from memory:\n" + h2
            p2 += "\n\n" + CODE_ONLY_RULE
            code = self._ask(p2)
            verdict, raw = self._verify(code, task_id)
            state.note(rounds, verdict, code=code, error=raw)
        self._rounds_hist.append({"round": rounds, "verdict": verdict, "err": error_digest(raw)})
        self._rounds_hist = self._rounds_hist[-ROUNDS_KEPT:]
        for c in self.verify_checks or []:
            try:
                os.unlink(c["_code_file"])
            except Exception:
                pass
        fell_back = False
        fallback_note = ""
        do_fallback = (verdict != "VERIFIED" and self.think_fallback)
        if do_fallback and self.think_require_memory and not self._memory_fed:
            fallback_note = "skipped: no memory material"
            do_fallback = False
        if do_fallback:
            fell_back = True
            rounds += 1
            err = error_digest(raw)
            for _v in check_rules(code, self.rules):
                err += chr(10) + _v
            h3 = self._hints_for(task_text, err)
            if h3:
                hint_used += 1
            p3 = state.render() + chr(10) + chr(10) + task_text + "\n\nPrevious error:\n" + err + history_block(self._rounds_hist) + prev_block(code)
            if schema_block:
                p3 += "\n\nApproach (L2):\n" + schema_block
            if h3:
                p3 += "\n\nHints from memory:\n" + h3
            p3 += "\n\n" + CODE_ONLY_RULE
            code = self._ask(p3, thinking=True, max_tokens=FALLBACK_MAX_TOKENS)
            verdict, raw = self._verify(code, task_id)
            state.note(rounds, verdict, code=code, error=raw)
        self._rounds_hist.append({"round": rounds, "verdict": verdict, "err": error_digest(raw)})
        self._rounds_hist = self._rounds_hist[-ROUNDS_KEPT:]
        persisted = []
        if self.schema_db:
            try:
                for sid in list(self._last_schema_ids) + list(self._last_trial_ids):
                    GOVERN.feedback(self.schema_db, sid, verdict == "VERIFIED")
            except Exception:
                pass  # 反馈失败不崩主循环（与记账同纪律）
        if verdict == "VERIFIED" and self.auto_persist:
            fid = self._persist(task_text, code, task_id, raw)
            if fid is not None:
                persisted = [fid]
        return SolveResult(code=code, verdict=verdict, rounds=rounds, evidence=raw,
                           schema_ids=list(self._last_schema_ids),
                           hint_used=hint_used, task_id=task_id,
                           records=[r["record_id"] for r in self._records],
                           persisted=persisted, fell_back=fell_back, trial_ids=self._last_trial_ids, fallback_note=fallback_note)

    def _persist(self, task_text, code, task_id, evidence=""):
        """记忆自动沉淀（D3§3 落地）：VERIFIED 的做法原文进 L3，去重键=Task+Solved。

        只沉淀已验证做法（FAILED/UNRESOLVED 永不自动入库，用户拍板）。
        存整条（题面＋解法＋闸证据），让未来同类任务的 [题面, 报错] 查询能 IDF 命中。
        """
        if not self.memory_db:
            return None
        if not code or code == "__NOT_CODE__":
            return None
        text = build_lesson(task_text, code, evidence)
        if text is None:
            return None
        try:
            header = chr(10).join([LESSON_TASK, (task_text or "").strip(), LESSON_SOLVED, ""])
            want = parse_lesson(text)["solved"]
            for cand in L3STORE.find_by_header(self.memory_db, header):
                got = parse_lesson(cand)
                if got is not None and (got["solved"] == want or L3STORE.token_jaccard(got["solved"], want) >= NEAR_DUP_JACCARD):
                    return None
            return L3STORE.add_fact(self.memory_db, PERSIST_KIND, text,
                                   verdict="VERIFIED", task_id=task_id)
        except Exception:
            return None
