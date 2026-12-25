# -*- coding: utf-8 -*-
"""从 Harness 会话记录里提炼项目记忆：会话档案(episode) + 可复用事实，全部带时间与项目标签。

用法：
  python tools/memory_ingest.py --project C:/bendiAI             # 处理最近有变动的会话
  python tools/memory_ingest.py --project C:/bendiAI --session <file.json> --force
  python tools/memory_ingest.py --watch --interval 120           # 常驻轮询（后台自动记忆）
"""
import argparse
import glob
import io
import json
import os
import sqlite3
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src", "adapter"))

SESS_DIR = os.environ.get("BENDIAI_SESS_DIR", "C:/Users/<user>/.dsh/storages/session_projcache/sessions")
DB = os.environ.get("BENDIAI_MEMORY_DB") or "C:/scratch/cni-x-proto/memory/prod-l3.db"
STATE = os.path.join(ROOT, "memory", "ingest_state.json")
LOG = os.path.join(ROOT, "reports", "memory_ingest.log")
EPISODE_CHARS = 7000


def log(msg):
    try:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with io.open(LOG, "a", encoding="utf-8") as f:
            f.write("%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg) + chr(10))
    except Exception:
        pass


def norm_project(p):
    p = (p or "").strip().replace("\\", "/").rstrip("/")
    if len(p) > 1 and p[1] == ":":
        p = p[0].lower() + p[1:]
    return ("proj:" + p) if p else ""


def load_state():
    try:
        with io.open(STATE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    with io.open(STATE, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)


def read_session(path):
    """返回 (cwd, turns, mtime)；turns=[{turn,prompt,response}]。"""
    try:
        with io.open(path, encoding="utf-8") as f:
            j = json.load(f)
    except Exception:
        return None, [], 0
    cwd = ((j.get("record") or {}).get("identity") or {}).get("cwd") or ""
    turns = (((j.get("record") or {}).get("rows") or {}).get("turnOutline") or {}).get("val", {}).get("turns") or []
    try:
        mtime = os.path.getmtime(path)
    except Exception:
        mtime = time.time()
    return cwd, turns, mtime


def build_episode(sid, turns, cwd, mtime):
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime))
    head = "会话 %s｜%s｜cwd=%s｜%d 轮" % (sid[:12], when, cwd, len(turns))
    lines = [head]
    budget = EPISODE_CHARS - len(head)
    for t in turns:
        p = " ".join((t.get("prompt") or "").split())[:220]
        r = " ".join((t.get("response") or "").split())[:420]
        seg = "#%s 用户: %s" % (t.get("turn"), p)
        if r:
            seg += chr(10) + "   助手: " + r
        if len(seg) > budget:
            lines.append("…（后续省略）")
            break
        lines.append(seg)
        budget -= len(seg)
    return chr(10).join(lines)


DISTILL_PROMPT = ("下面是用户在 Windows 电脑上干活的会话记录。请提炼 3-8 条**可复用的事实**，"
                  "每条按这个 JSON 结构输出：{\"kind\":\"decision|change|detail|lesson\",\"text\":\"一句话中文\"}。"
                  "text 要具体：包含对象名/路径/命令/结论（例如「把本地 llama 模型停掉，改用联网强模型，空闲内存从 8.7GB 回到 21GB」）。"
                  "只输出 JSON 数组，不要解释。")


def distill(episode):
    try:
        import strong_brain as SB
        from brain import PromptRequest
        brain = SB.make_strong_brain()
        if brain is None:
            return []
        txt = ""
        for mt, cut in ((2500, 7000), (3500, 4500), (3500, 2500)):
            res = brain.generate(PromptRequest([{"role": "user", "content": DISTILL_PROMPT + chr(10) + chr(10) + episode[:cut]}],
                                               params={"max_tokens": mt, "temperature": 0.2, "reasoning_effort": "low"}))
            txt = (getattr(res, "text", "") or "").strip()
            if txt:
                break
            log("distill 空回（finish=%s, max_tokens=%d），重试" % (getattr(res, "finish_reason", "?"), mt))
        if not txt:
            log("distill 返回空文本（finish=%s）" % getattr(res, "finish_reason", "?"))
        i, j = txt.find("["), txt.rfind("]")
        if i < 0 or j <= i:
            log("distill 原始输出无法解析: " + txt[:300])
        if i >= 0 and j > i:
            data = json.loads(txt[i:j + 1])
            out = []
            for d in data:
                if isinstance(d, dict) and (d.get("text") or "").strip():
                    out.append((d.get("kind") or "detail", d["text"].strip()[:500]))
            return out
    except Exception as e:
        log("distill 失败: %s" % str(e)[:200])
    return []


def insert_fact(kind, text, task_id, created_at, source, replace=False):
    """直接写库（可指定时间）。replace=True 时同 (kind, source, task_id) 覆盖旧的。"""
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    cx = sqlite3.connect(DB)
    try:
        if replace:
            cx.execute("DELETE FROM facts WHERE kind=? AND source_record_id=? AND task_id=?", (kind, source, task_id))
        row = cx.execute("SELECT id FROM facts WHERE kind=? AND text=?", (kind, text)).fetchone()
        if row:
            return False
        cx.execute("INSERT INTO facts (kind, text, verdict, source_record_id, task_id, created_at) VALUES (?,?,?,?,?,?)",
                   (kind, text, "VERIFIED", source, task_id, created_at))
        cx.commit()
        return True
    finally:
        cx.close()


def detect_extra_projects(episode, base):
    """正文里反复出现的项目路径 → 额外归档（保证"在哪个项目干的活"能被检索到）。"""
    import re as _re
    found = []
    for m in _re.findall(r"([A-Za-z]:[\\/][^\s，,。；;\"']{2,60})", episode or ""):
        p = m.rstrip("/").rstrip(chr(92))
        tag = norm_project(p)
        if not tag or tag == base:
            continue
        found.append(tag)
    # 只保留出现 >=2 次的，避免噪音
    out = []
    for t in found:
        if found.count(t) >= 4 and len(t) > 5 and t not in out:
            out.append(t)
    return out[:3]


def process(path, project, force=False, state=None, no_distill=False):
    sid = os.path.basename(path)
    cwd, turns, mtime = read_session(path)
    if not turns:
        return 0
    proj = norm_project(project or cwd)
    key = sid
    st = (state or {}).get(key) or {}
    if not force and st.get("turns") == len(turns) and st.get("mtime") == int(mtime):
        return 0
    episode = build_episode(sid, turns, cwd, mtime)
    n = 0
    extra = detect_extra_projects(episode, proj)  # 总会话都做自动识别
    if insert_fact("episode", episode, proj, mtime, sid, replace=True):
        n += 1
    for tag in extra:  # 额外归档：该项目专用副本
        if insert_fact("episode", episode, tag, mtime, sid, replace=True):
            n += 1
    if not no_distill:
        facts = distill(episode)
        for kind, text in facts:
            if insert_fact(kind, text, proj, mtime, sid):
                n += 1
            for tag in extra:
                if insert_fact(kind, text, tag, mtime, sid):
                    n += 1
    if state is not None:
        state[key] = {"turns": len(turns), "mtime": int(mtime), "project": proj, "ingested_at": time.time()}
    log("会话 %s -> 项目 %s 新增 %d 条" % (sid[:16], proj, n))
    return n


def candidates(minutes=180):
    files = glob.glob(os.path.join(SESS_DIR, "*.json"))
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    now = time.time()
    return [p for p in files if (now - os.path.getmtime(p)) <= minutes * 60]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="C:/bendiAI")
    ap.add_argument("--session", default="")
    ap.add_argument("--minutes", type=int, default=180)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--interval", type=int, default=120)
    ap.add_argument("--no-distill", action="store_true")
    ap.add_argument("--session-cwd", action="store_true", help="只用会话自身 cwd 作项目（不看 --project）")
    args = ap.parse_args(argv)

    project = "" if args.session_cwd else args.project
    if args.watch:
        log("watch 启动 project=%s interval=%ds" % (project or "(会话cwd)", args.interval))
        while True:
            try:
                st = load_state()
                total = 0
                for p in candidates(args.minutes):
                    total += process(p, project, state=st, no_distill=args.no_distill)
                save_state(st)
                if total:
                    log("本轮新增 %d 条" % total)
            except Exception as e:
                log("轮询异常: %s" % str(e)[:200])
            time.sleep(max(30, args.interval))
        return 0

    st = load_state()
    targets = [args.session] if args.session else candidates(args.minutes)
    total = 0
    for p in targets:
        if p and os.path.isfile(p):
            total += process(p, project, force=args.force, state=st, no_distill=args.no_distill)
    save_state(st)
    print("新增记忆 %d 条（库=%s）" % (total, DB))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
