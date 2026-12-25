# Generate knowledge base from Qwen4-35B (big model = more knowledge) -> external KB for 9B RAG.
import os, json, re, urllib.request
API = "http://localhost:8097/v1/chat/completions"
KB = r"C:\权重研究\knowledge_base\kb.json"
os.makedirs(os.path.dirname(KB), exist_ok=True)

TOPICS = [
    "世界各国的首都", "中国的主要城市和省份", "常见化学元素和化学式", "著名历史人物和事件",
    "基础物理常数和定律", "常见数学公式和定理", "编程语言和计算机基础概念", "生物学常识",
    "天文和太阳系", "医学和健康常识", "地理和世界之最", "著名文学作品和作者",
    "经济学基础概念", "常见疾病和症状", "计算机网络和互联网", "人工智能基础概念",
    "中国传统节日和文化", "世界著名科学家", "常见法律常识", "营养和食物",
]


def ask(q):
    body = json.dumps({"messages":[{"role":"user","content":q}],"max_tokens":800,"temperature":0.3,
                       "reasoning_effort":"none"}).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type":"application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=300).read())
    return r["choices"][0]["message"].get("content","")


def parse_facts(text):
    facts = []
    for line in text.splitlines():
        line = line.strip().lstrip("-*•0123456789.、) ").strip()
        if len(line) > 8 and len(line) < 200 and not line.endswith("：") and not line.endswith(":"):
            facts.append(line)
    return facts


def main():
    facts = []
    if os.path.exists(KB):
        facts = json.load(open(KB, encoding="utf-8"))
    print(f"start with {len(facts)} facts", flush=True)
    for i, topic in enumerate(TOPICS):
        try:
            txt = ask(f"请列出关于「{topic}」的20条重要事实，每条一行，简短准确，只给事实不要解释。")
            new = parse_facts(txt)
            facts.extend(new)
            print(f"  [{i+1}/{len(TOPICS)}] {topic}: +{len(new)} facts (total {len(facts)})", flush=True)
        except Exception as e:
            print(f"  {topic}: ERR {str(e)[:60]}", flush=True)
    # dedup
    seen = set(); uniq = []
    for f in facts:
        if f not in seen:
            seen.add(f); uniq.append(f)
    json.dump(uniq, open(KB, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\nKB built: {len(uniq)} unique facts -> {KB}", flush=True)


if __name__ == "__main__":
    main()