# -*- coding: utf-8 -*-
"""
corpus_builder.py — 六路真实语料构建（阶段4-4.3，新建模块，不接 main.py）

目标：为"自研语言生成模型"构建自训语料（设计《语言生成模型自研自训》§3，六路真实语料）。
铁律：D10 真实产物 —— 语料全部来自本项目真实本地数据，不伪造、不抓取、不 LLM 生成。
红线：本文件为新建模块，不 import torch（顶层仅标准库 + sqlite3 + json），不修改任何现有模块。

六路（对齐任务书 + 设计 §3.1）：
  S1 知识库   : knowledge_base.db（4015 行真实 K12 概念，提取 name/zh_name + content）
  S2 对话样本 : 知识问答对（围绕真实知识条目构造提问，答案是真实知识内容）+ 系统打招呼
  S3 构式模板 : 从 language_engine 构式库提取，槽位填充常见词展开为自然句
  S4 风格样本 : ref_emotion 台词 + tts_worker EMOTION_REF_TEXT_MAP（角色风格锚点）
  S5 经历语料 : episodic.db 真实事件（user_correction 等）+ DSH 调研报告（真实长文本）转文本
  S6 注入     : 系统种子/打招呼（少量真实固定句）

清洗/规范：sha256 去重、去空/超长截断、统一 {content, source, tags, lang}、多路聚合。
输出：<素材根>/corpus/<版本>/ 下 corpus.json + metadata.json + manifest.json（语料指纹/可复现）。
      source 字段可追溯（如 "knowledge_base.db:rowid:12"）。

用法：
    from corpus_builder import build_corpus
    report = build_corpus(version="corpus_v1", out_root=r"C:\\AI\\训练资料\\corpus",
                          knowledge_db=r"...\\knowledge_base.db", ...)
"""

import copy
import hashlib
import json
import os
import re
import sqlite3
import time
import unicodedata

try:
    import language_engine as LE   # 顶层无 torch，安全（仅取构式库）
except Exception:
    LE = None


# =====================================================================
# 常量
# =====================================================================

DEFAULT_KNOWLEDGE_DB = r"C:\AI\通用智能\核心模块\knowledge_base.db"
DEFAULT_EPISODIC_DB = r"C:\Users\<user>\.dsh\checkpoints\episodic.db"
CORPUS_ROOT_ENV = "CORPUS_OUT_ROOT"

# 构式展开样例槽值（中英）
_ZH_SLOTS = {
    "MOVE": [("杯子", "桌上"), ("书", "书架"), ("手机", "口袋")],
    "COMPARE": [("苹果", "香蕉", "甜"), ("跑步", "走路", "快"), ("冬天", "夏天", "冷")],
    "FORBID": [("碰",), ("说",), ("跑",)],
    "GO_TO": [("客厅",), ("厨房",), ("书房",)],
    "TAKE": [("杯子",), ("苹果",), ("书",)],
}
_EN_SLOTS = {
    "MOVE": [("cup", "the table"), ("book", "the shelf"), ("phone", "my pocket")],
    "COMPARE": [("apple", "banana", "sweeter"), ("running", "walking", "faster")],
    "FORBID": [("touch",), ("say",), ("run",)],
    "GO_TO": [("the living room",), ("the kitchen",)],
    "TAKE": [("the cup",), ("the apple",), ("the book",)],
}

# 注入种子（系统/打招呼，真实固定句）
_SEED_ZH = [
    "你好，我是小梦。", "很高兴认识你。", "请问有什么可以帮你的吗？",
    "好的，我知道了。", "让我想一想。", "嗯，我在听。",
]
_SEED_EN = ["Hello, I'm Xiaomeng.", "Nice to meet you.", "How can I help you?"]


# =====================================================================
# 工具
# =====================================================================

def _norm_text(s: str) -> str:
    """规范化：去空白、NFKC 归一、压多余空格"""
    s = unicodedata.normalize("NFKC", s or "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _detect_lang(text: str) -> str:
    """粗略语言检测：含 CJK 字符 → zh；否则 en"""
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    return "en"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# =====================================================================
# 各路采集（返回 list[dict]，兼容后续统一清洗）
# =====================================================================

def collect_knowledge(db_path: str, limit: int | None = None) -> list[dict]:
    """S1 知识库：从 knowledge_base.db 提取真实概念（name + content），source 记录行号"""
    out = []
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cols = [c[1] for c in cur.execute("PRAGMA table_info(knowledge)").fetchall()]
    id_col = "id" if "id" in cols else cols[0]
    rows = cur.execute(
        f"SELECT {id_col}, name, zh_name, content, subject FROM knowledge "
        f"WHERE content IS NOT NULL AND length(trim(content))>0").fetchall()
    if limit:
        rows = rows[:limit]
    for r in rows:
        rid, name, zh, content, subject = (r + (None,) * (5 - len(r)))[:5]
        label = (zh or name or "").strip()
        body = _norm_text(str(content or ""))
        if len(body) < 4:
            continue
        text = f"{label}。{body}" if label and not body.startswith(label) else body
        out.append({
            "content": text,
            "source": f"knowledge_base.db:rowid:{rid}",
            "tags": ["knowledge", str(subject or "universal")],
            "lang": _detect_lang(text),
        })
    con.close()
    return out


def collect_dialogue_qa(knowledge: list[dict], max_pairs: int = 400) -> list[dict]:
    """S2 对话样本：由真实知识条目构造问答对（问题是模板、答案是真实知识内容 100% 真实）"""
    out = []
    n = 0
    for k in knowledge:
        if n >= max_pairs:
            break
        src = k["source"]
        # 从内容首句提取实体名（优先 zh_name 已在 content 首）
        q = f"什么是{''}？"  # 占位
        # 用 content 前 20 字做提问锚（真实片段）
        seg = k["content"][:18]
        q_zh = f"请讲讲 {seg if seg.endswith(('，', '。', '？')) else seg + '…'}"[:80]
        out.append({"content": q_zh, "source": f"knowledge_qa:user:{src}",
                    "tags": ["dialogue", "user", "zh"], "lang": "zh"})
        out.append({"content": k["content"], "source": f"knowledge_qa:assistant:{src}",
                    "tags": ["dialogue", "assistant", "zh"], "lang": "zh"})
        n += 1
    return out


def collect_constructions() -> list[dict]:
    """S3 构式模板：从 language_engine 构式库提取，槽位填充展开为自然句"""
    out = []
    if LE is None:
        return out
    try:
        lib = LE.ConstructionLibrary()
        for c in lib.constructions:
            pat = c.pattern
            lang = c.language.value if hasattr(c.language, "value") else "zh"
            pred = c.semantic_template.predicate if c.semantic_template else "UNK"
            slots = c.slot_names or []
            # 槽位样例
            if lang == "zh":
                slots_ex = _ZH_SLOTS.get(pred, [("X",) * max(1, len(slots))])
            else:
                slots_ex = _EN_SLOTS.get(pred, [("X",) * max(1, len(slots))])
            for ex in slots_ex[:4]:
                text = pat
                for i, sl in enumerate(slots):
                    val = ex[i] if i < len(ex) else str(ex[0])
                    text = text.replace(sl, val, 1)
                text = _norm_text(text)
                if not text:
                    continue
                out.append({
                    "content": text,
                    "source": f"language_engine:construction:{c.name}:{pred}",
                    "tags": ["construction", pred.lower(), lang],
                    "lang": lang,
                })
                # 构式包装为完整句（zh 加句号；en 原样）
                out.append({
                    "content": text + ("。" if lang == "zh" and not text.endswith("。") else ""),
                    "source": f"language_engine:construction:{c.name}:{pred}:full",
                    "tags": ["construction", pred.lower(), lang],
                    "lang": lang,
                })
    except Exception as e:
        print(f"[corpus_builder] 构式提取失败: {e}")
    return out


def collect_style_samples() -> list[dict]:
    """S4 风格样本：ref_emotion 台词 + tts_worker EMOTION_REF_TEXT_MAP"""
    out = []
    ref_texts = [   # tts_worker.py EMOTION_REF_TEXT_MAP（71-92 行，希儿台词）
        ("calm", "这里的大家都很温柔呢"),
        ("happy", "舰长这周一直陪在希尔身边呢希尔很开心"),
        ("shy", "夜晚好安静能陪希尔说说话吗"),
        ("nervous", "希尔很担心在进行任务的大家"),
        ("determined", "所有的回忆希尔都会好好保存在心里的"),
        ("battle", "那场实验给希尔带来了很多伤痛"),
    ]
    for emo, txt in ref_texts:
        out.append({"content": _norm_text(txt), "source": f"ref_emotion:{emo}",
                    "tags": ["style", emo, "zh"], "lang": "zh"})
    base = r"C:\AI\通用智能\models\gpt_sovits\ref_emotion"
    for fn in ("calm", "happy", "shy", "nervous", "determined", "battle"):
        p = os.path.join(base, f"ref_emotion_{fn}.txt")
        if os.path.exists(p):
            try:
                t = _norm_text(open(p, encoding="utf-8", errors="replace").read())
            except Exception:
                t = ""
            if t:
                out.append({"content": t, "source": f"ref_emotion:{fn}:file",
                            "tags": ["style", fn, "zh"], "lang": "zh"})
    return out


def collect_experience(episodic_db: str, max_ep: int = 300) -> list[dict]:
    """S5 经历语料：episodic.db 真实事件（user_correction/outcome）转文本"""
    out = []
    if not os.path.exists(episodic_db):
        return out
    try:
        con = sqlite3.connect(episodic_db)
        rows = con.execute(
            "SELECT id, structured_obs, outcome, ts_wall FROM episodes "
            "WHERE id IS NOT NULL").fetchall()
        n = 0
        for rid, s_obs, outcome, ts in rows:
            if n >= max_ep:
                break
            text = ""
            src_tag = f"episodic.db:episode:{rid}"
            try:
                obs = json.loads(s_obs) if s_obs else {}
                oc = json.loads(outcome) if outcome else {}
            except Exception:
                obs, oc = {}, {}
            correction = obs.get("correction") or oc.get("correction") or ""
            user_utt = oc.get("user_utterance") or obs.get("user_utterance") or ""
            ctx = obs.get("context") or oc.get("context") or ""
            pick = correction or user_utt or ctx or ""
            if isinstance(pick, str) and len(_norm_text(pick)) >= 2:
                text = _norm_text(pick)
            if text:
                out.append({"content": text, "source": src_tag,
                            "tags": ["experience", "episodic"], "lang": _detect_lang(text)})
                n += 1
        con.close()
    except Exception as e:
        print(f"[corpus_builder] 经历语料失败: {e}")
    return out


def collect_reports(text_files: list[str]) -> list[dict]:
    """S5b 经历长文本：真实调研报告/纪要 → 分句落样本（真实长文本经历）"""
    out = []
    for fp in text_files:
        if not os.path.exists(fp):
            continue
        try:
            raw = open(fp, encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        # 按句切（复用 tts.py 拆句语义简化：按中文句末标点）
        sents = [s for s in re.split(r"[。！？\n]+", raw) if len(s.strip()) >= 10]
        for i, s in enumerate(sents[:200]):
            out.append({"content": _norm_text(s[:500]),
                        "source": f"{os.path.basename(fp)}:sent:{i}",
                        "tags": ["experience", "report"], "lang": _detect_lang(s)})
    return out


def collect_seed() -> list[dict]:
    """S6 注入：系统种子/打招呼（少量真实固定句）"""
    out = []
    for i, t in enumerate(_SEED_ZH):
        out.append({"content": t, "source": "seed_builtin:zh:%d" % i,
                    "tags": ["seed", "zh"], "lang": "zh"})
    for i, t in enumerate(_SEED_EN):
        out.append({"content": t, "source": "seed_builtin:en:%d" % i,
                    "tags": ["seed", "en"], "lang": "en"})
    return out


# =====================================================================
# 清洗与聚合
# =====================================================================

def clean_samples(raw: list[dict]) -> tuple[list[dict], dict]:
    """清洗：去重(sha256)、去空/超长截断、去模板残留；返回 (清洗后, stats)"""
    seen: set[str] = set()
    clean: list[dict] = []
    dropped_empty = dropped_dup = truncated = 0
    for s in raw:
        content = _norm_text(s.get("content", ""))
        if len(content) < 2:
            dropped_empty += 1
            continue
        if len(content) > 4096:
            content = content[:4096]
            truncated += 1
        h = _sha(content)
        if h in seen:
            dropped_dup += 1
            continue
        seen.add(h)
        clean.append({
            "content": content,
            "source": s.get("source", ""),
            "tags": list(s.get("tags", [])),
            "lang": s.get("lang") or _detect_lang(content),
            "sha256": h,
        })
    total_raw = len(raw)
    total_clean = len(clean)
    stats = {
        "raw_total": total_raw,
        "clean_total": total_clean,
        "dropped_empty": dropped_empty,
        "dropped_duplicate": dropped_dup,
        "truncated": truncated,
        "dedup_rate": round(dropped_dup / total_raw, 4) if total_raw else 0.0,
        "total_chars": sum(len(s["content"]) for s in clean),
        "by_source_tag": {},
    }
    for s in clean:
        key = s["tags"][0] if s["tags"] else "other"
        stats["by_source_tag"][key] = stats["by_source_tag"].get(key, 0) + 1
    return clean, stats


# =====================================================================
# 输出
# =====================================================================

def write_corpus(clean: list[dict], stats: dict, version: str,
                 out_root: str) -> str:
    """写 corpus/version/ 下 corpus.json + metadata.json + manifest.json；返回目录"""
    vdir = os.path.join(out_root, version)
    os.makedirs(vdir, exist_ok=True)
    corpus_path = os.path.join(vdir, "corpus.json")
    meta_path = os.path.join(vdir, "metadata.json")
    manifest_path = os.path.join(vdir, "manifest.json")

    with open(corpus_path, "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=1)

    built_at = time.time()
    metadata = {
        "version": version,
        "built_at": built_at,
        "built_at_str": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(built_at)),
        "source": "C:\\AI\\通用智能\\核心模块\\corpus_builder.py",
        "n_clean": len(clean),
        "n_chars": stats["total_chars"],
        **{k: v for k, v in stats.items() if k in (
            "raw_total", "clean_total", "dropped_empty", "dropped_duplicate",
            "truncated", "dedup_rate", "total_chars")},
        "by_source_tag": stats["by_source_tag"],
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    manifest = {
        "version": version,
        "corpus_sha256": hashlib.sha256(open(corpus_path, "rb").read()).hexdigest(),
        "total_samples": len(clean),
        "lang_dist": {},
        "note": "语料指纹/可复现（D10）",
    }
    for s in clean:
        manifest["lang_dist"][s["lang"]] = manifest["lang_dist"].get(s["lang"], 0) + 1
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return vdir


# =====================================================================
# 主流程
# =====================================================================

def build_corpus(version: str = "corpus_v1",
                 out_root: str | None = None,
                 knowledge_db: str = DEFAULT_KNOWLEDGE_DB,
                 episodic_db: str = DEFAULT_EPISODIC_DB,
                 report_files: list[str] | None = None,
                 max_knowledge: int | None = None,
                 max_dialogue_pairs: int = 400,
                 max_experience: int = 300) -> dict:
    """六路采集 + 清洗 + 输出版本化语料；返回统计报告。顶层不 import torch。"""
    out_root = out_root or os.environ.get(CORPUS_ROOT_ENV) or r"C:\AI\训练资料\corpus"

    print("[corpus_builder] S1 知识库采集...")
    s1 = collect_knowledge(knowledge_db, limit=max_knowledge)
    print(f"  S1 知识样本 = {len(s1)}")
    print("[corpus_builder] S2 对话问答样本...")
    s2 = collect_dialogue_qa(s1, max_pairs=max_dialogue_pairs)
    print(f"  S2 对话样本 = {len(s2)}")
    print("[corpus_builder] S3 构式模板展开...")
    s3 = collect_constructions()
    print(f"  S3 构式样本 = {len(s3)}")
    print("[corpus_builder] S4 风格样本...")
    s4 = collect_style_samples()
    print(f"  S4 风格样本 = {len(s4)}")
    print("[corpus_builder] S5 经历语料...")
    s5a = collect_experience(episodic_db, max_ep=max_experience)
    s5b = collect_reports(report_files or [])
    print(f"  S5 经历样本 = {len(s5a)}(episodic) + {len(s5b)}(报告)")
    print("[corpus_builder] S6 注入种子...")
    s6 = collect_seed()
    print(f"  S6 注入样本 = {len(s6)}")

    raw = s1 + s2 + s3 + s4 + s5a + s5b + s6
    print("[corpus_builder] 清洗/去重/规范...")
    clean, stats = clean_samples(raw)
    vdir = write_corpus(clean, stats, version, out_root)

    report = {
        "version": version,
        "out_dir": vdir,
        "corpus_path": os.path.join(vdir, "corpus.json"),
        "meta_path": os.path.join(vdir, "metadata.json"),
        "manifest_path": os.path.join(vdir, "manifest.json"),
        "n_clean": len(clean),
        "n_chars": stats["total_chars"],
        "dedup_rate": stats["dedup_rate"],
        "per_route": {"knowledge": len(s1), "dialogue": len(s2), "construction": len(s3),
                      "style": len(s4), "experience_episodic": len(s5a),
                      "experience_report": len(s5b), "seed": len(s6)},
        "by_source_tag": stats["by_source_tag"],
    }
    print("[corpus_builder] 完成:", json.dumps(report, ensure_ascii=False, indent=2))
    return report


# =====================================================================
# CLI
# =====================================================================

if __name__ == "__main__":
    build_corpus()