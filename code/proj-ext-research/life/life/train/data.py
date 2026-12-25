"""数据管线：把本地语料（jsonl，text 字段）变成模型能吃的连续 token 流。

尊重语料自带的白名单（只读 approved_main，屏蔽 blocked/评测集），见证集按文档哈希切出、永不训练。
词表用字符级（中文一字一词）+ 字节回退，与 life/model/vocab.py 一致。
"""
import hashlib
import json
import random
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from life.model import vocab as V

_BEIJING = timezone(timedelta(hours=8))


def real_time_tokens(voc, now=None, fmt="%H:%M"):
    """现实时间（默认北京时间）编码成内容 token。这是一路永不断的接地感知：
    它从外部真实时钟来、模型自己造不出，持续注入同一输入/学习流，锚住内部、杜绝闭环空转放大噪声。
    时间本身也是可学的感知（模型学着预测它、懂节奏）。fmt 可调粒度；快 loop 里分钟级近似恒定，熵低不主导损失。"""
    now = now or datetime.now(_BEIJING)
    return voc.encode(now.strftime(fmt))


def time_item(voc, now=None, fmt="%H:%M"):
    """一拍里的时间感知项，和外界内容并排进同一个输入口（输入口=学习入口，时序天然内建）。"""
    return ("<时>", real_time_tokens(voc, now, fmt))


def _approved_files(root: Path, category_dir: str):
    """按白名单取文件。兼容 v1（approved_main）与 v2（approved_main_sources）；blocked 按相对路径前缀屏蔽。
    没有白名单就全读，但跳过候选/评测目录。"""
    cat = root / category_dir
    wl = cat / "训练白名单.json"
    if wl.exists():
        w = json.loads(wl.read_text(encoding="utf-8"))
        srcs = w.get("approved_main_sources") or w.get("approved_main") or []
        dirs = [cat / d for d in srcs]
        blocked = list(w.get("blocked", []))
    else:
        dirs = [cat]
        blocked = ["99_", "98_"]
    out = []
    for d in dirs:
        if not d.exists():
            continue
        for f in sorted(d.rglob("*.jsonl")):
            rel = f.relative_to(cat).as_posix()
            if any(rel.startswith(b) for b in blocked):
                continue
            out.append(f)
    return out


def is_witness_doc(text: str, mod: int) -> bool:
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)
    return h % mod == 0


def load_texts(root, categories, limit=None, wit_mod=10):
    """返回 (训练文本列表, 见证文本列表)。见证按文档哈希切出，与训练互不相交。"""
    root = Path(root)
    train, wit = [], []
    for c in categories:
        for f in _approved_files(root, c):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        t = json.loads(line).get("text", "")
                    except Exception:
                        continue
                    if not t:
                        continue
                    (wit if is_witness_doc(t, wit_mod) else train).append(t)
                    if limit and len(train) + len(wit) >= limit:
                        return train, wit
    return train, wit


def build_vocab(texts, size=8192, sample=2000):
    rnd = random.Random(0)
    pool = texts if len(texts) <= sample else rnd.sample(texts, sample)
    return V.Vocab.build("".join(pool), size)


def save_vocab(voc, path):
    """词表是模型一生状态的一部分，跟着 checkpoint 一起存/取（V2 的记忆笔记：模型本身不是词表）。
    存 chars 列表，加载回来 c2i/size/end_ids 重建，特殊 token 与字节回退的位置编码在 vocab.py 里固定。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(voc.chars, f, ensure_ascii=False)


def load_vocab(path):
    with open(path, encoding="utf-8") as f:
        return V.Vocab(json.load(f))


def clean_text(t):
    """文章自带的换行和 Markdown 符号会触发切句，把一条经历切成 1–9 字的碎句（14 §4.3 实测）。
    去掉它们：段落边界变成空格，Markdown 标记符号直接删；真正的句末标点保留。"""
    t = t.replace("\r", "")
    t = re.sub(r"^#{1,6}\s*", "", t, flags=re.M)               # 标题
    t = re.sub(r"^\s*(>{1,3}\s*)+", "", t, flags=re.M)         # 引用
    t = re.sub(r"^\s*[-*+]\s+", "", t, flags=re.M)             # 无序列表
    t = re.sub(r"^\s*\d+\.\s+", "", t, flags=re.M)             # 有序列表
    t = re.sub(r"^\s*```.*$", "", t, flags=re.M)               # 代码围栏
    t = re.sub(r"(\*\*|__|\*_|_\*|~~|`)+", "", t)              # 行内标记
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)             # 链接留文字
    t = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", t)            # 图片留 alt
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()


def make_stream(texts, voc, seed=0):
    """造流函数：把若干文档拼成连续 token 流。文档之间用 <空> 隔开——它同时是事件边界（17 号 §1），
    让位置条目不会跨文档借回。文档内先 clean_text。返回 (ids, [])。"""
    rnd = random.Random(seed)
    enc = voc.encode
    gap = [V.SPECIAL_ID["<空>"]]

    def make(rng):
        buf = []
        while len(buf) < 4096:
            buf += enc(clean_text(texts[rnd.randrange(len(texts))])) + gap
        return buf, []
    return make


# ---- 对话流（17 号 §1 事件边界 + 负责人 12-01：学习目标不是猜文章下一个字，是"听了对方的话自己该回什么"） ----
_SPEAKER = re.compile(r"^([^：:]{1,12})[：:]\s*")


def dialogue_turns(d):
    """一条对话记录 → 轮次列表（每轮一个字符串）。优先结构化 dialogue 列表；否则按"甲：/名字："前缀切 text。"""
    if d.get("dialogue"):
        return [str(t).strip() for t in d["dialogue"] if str(t).strip()]
    t = d.get("text") or ""
    turns, cur = [], None
    for line in t.split("\n"):
        line = line.strip()
        if not line:
            continue
        m = _SPEAKER.match(line)
        if m:
            if cur is not None:
                turns.append(cur)
            cur = line[m.end():].strip()
        elif cur is not None:
            cur = cur + " " + line
    if cur is not None:
        turns.append(cur)
    return turns


def make_dialogue_stream(records, voc, seed=0, min_turns=2):
    """对话流：一拍 = 对方的话（<外> 格）→ <自> → 自己的回话（<说> 格）→ <止>。
    模型是对话里的后发言一方：学的是"听了上句，下一句该说什么"（语言损失照常，所有 token 都算）。
    <自> 同时是事件边界：一轮对话一个事件，位置条目不跨轮借回。多条对话之间用 <空> 隔开。
    多人对话：最后发言者当"自己"，其余全当外界。"""
    rnd = random.Random(seed)
    enc = voc.encode
    W, S, SAY, STOP, EMPTY = (V.SPECIAL_ID[k] for k in ("<外>", "<自>", "<说>", "<止>", "<空>"))
    talks = [ts for ts in (dialogue_turns(d) for d in records) if len(ts) >= min_turns]

    def make(rng):
        buf = []
        while len(buf) < 4096:
            ts = talks[rnd.randrange(len(talks))]
            # 奇数轮：对方说 → 自己回；最后一轮若是对方说的，模型只听不回（也是真实情况）
            for i in range(0, len(ts) - 1, 2):
                buf += [W] + enc(clean_text(ts[i])) + [STOP, S, SAY] + enc(clean_text(ts[i + 1])) + [STOP]
            if len(ts) % 2 == 1:
                buf += [W] + enc(clean_text(ts[-1])) + [STOP, S, V.SPECIAL_ID["<静>"], STOP]
            buf += [EMPTY]
        return buf, []
    return make


# 各来源 jsonl 的字段名不统一：问题字段与答案/解答字段按优先级取第一个非空的。
_Q_FIELDS = ("question", "problem", "instruction", "input", "prompt")
_A_FIELDS = ("answer", "solution", "response", "output", "content")


def record_text(d):
    """把一条 jsonl 记录统一成文档文本：优先 text；否则 问题字段 + 答案/解答字段。取不到就返回空串。
    只用于见证哈希切分与造流；阶段 4 的问题/答案分离提取在 life/train/stages.py。"""
    t = d.get("text")
    if t:
        return t
    q = next((str(d[k]) for k in _Q_FIELDS if d.get(k)), "")
    a = next((str(d[k]) for k in _A_FIELDS if d.get(k)), "")
    return (q + "\n" + a).strip()


def _iter_records(files):
    """逐条读 jsonl，跳过坏行/空记录；文件按需惰性读，超大文件不会被整体加载。"""
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if isinstance(d, dict) and record_text(d):
                    yield d


def load_records(root, categories, limit=None, wit_mod=10, balance=False):
    """同 load_texts 的白名单与见证规则，但保留整条 jsonl 记录（数学等语料没有 text 字段，字段名各来源不同）。
    返回 (训练记录, 见证记录)；见证按 record_text 的哈希切出，与训练互不相交。
    balance=True 时按来源（文件所在目录；都在同一目录就按文件）轮流各取一条，不让单一超大源统治分布（语料的采样规矩）。"""
    root = Path(root)
    train, wit = [], []

    def take(d):
        (wit if is_witness_doc(record_text(d), wit_mod) else train).append(d)

    def full():
        return limit and len(train) + len(wit) >= limit

    for c in categories:
        files = _approved_files(root, c)
        if not balance:
            for d in _iter_records(files):
                take(d)
                if full():
                    return train, wit
            continue
        groups = {}
        for f in files:
            groups.setdefault(f.parent, []).append(f)
        if len(groups) == 1:                  # 全在一个目录里：按文件轮流，来源粒度退到文件
            groups = {f: [f] for f in files}
        iters = [_iter_records(g) for g in groups.values()]
        while iters and not full():
            alive = []
            for it in iters:
                d = next(it, None)
                if d is not None:
                    take(d)
                    alive.append(it)
                if full():
                    break
            iters = alive
    return train, wit
