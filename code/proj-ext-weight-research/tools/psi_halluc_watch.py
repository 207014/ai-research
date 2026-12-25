# Psi-lang hallucination watcher: analyze logged conversations for hallucination signals.
# Flags: low confidence (min_conf), factual errors (vs known facts), overconfident-wrong.
import os, json, re
LOG = r"C:\权重研究\halluc_watch\conversations.jsonl"
OUT = r"C:\权重研究\halluc_watch"

# known facts for automated checking (question keyword -> expected substring)
FACTS = {
    "中国的首都": "北京", "法国首都": "巴黎", "日本首都": "东京", "英国首都": "伦敦",
    "德国首都": "柏林", "美国首都": "华盛顿", "加拿大首都": "渥太华", "澳大利亚首都": "堪培拉",
    "水的化学式": "H2O", "光速": "30万", "地球形状": "球",
}


def last_user_text(msgs):
    for m in reversed(msgs):
        if m.get("role") == "user":
            c = m.get("content", "")
            if isinstance(c, list):
                c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
            return c
    return ""


def analyze():
    if not os.path.exists(LOG):
        print("no log yet"); return
    rows = []
    for line in open(LOG, encoding="utf-8"):
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    print(f"=== analyzing {len(rows)} conversations ===")
    flagged = []
    for i, e in enumerate(rows):
        ans = e.get("answer", "") or ""
        mc = e.get("min_conf")
        u = last_user_text(e.get("messages", []))
        reasons = []
        # low confidence
        if mc is not None and mc < 0.5:
            reasons.append(f"低置信{mc:.2f}")
        # fact check
        for kw, expect in FACTS.items():
            if kw in u and ans and expect not in ans:
                reasons.append(f"事实疑错(应含{expect})")
        # empty answer with content expected
        if not ans.strip() and not e.get("reasoning"):
            reasons.append("空答")
        if reasons:
            flagged.append((i, u[:40], ans[:40], reasons))
    print(f"flagged {len(flagged)} suspicious:")
    for i, u, a, r in flagged[-20:]:
        print(f"  #{i} 问={u!r} 答={a!r} -> {r}")
    json.dump([dict(idx=i, user=u, answer=a, reasons=r) for i, u, a, r in flagged],
              open(f"{OUT}/flagged.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if not flagged:
        print("无明显幻觉信号（或对话尚少）")


if __name__ == "__main__":
    analyze()