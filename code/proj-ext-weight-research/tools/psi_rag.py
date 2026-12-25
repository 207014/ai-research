# Psi-lang RAG: external knowledge base retrieval (decoupled from model weights).
# KB = list of facts. Retrieval = char-ngram TF-IDF cosine (no model needed, works for Chinese).
# augment() injects top-k retrieved facts into the prompt so the small model answers grounded.
import os, json, math, re
from collections import Counter

KB_PATH = r"C:\权重研究\knowledge_base\kb.json"


def _ngrams(text, n=2):
    text = re.sub(r"\s+", "", text)
    return [text[i:i+n] for i in range(len(text) - n + 1)] if len(text) >= n else [text]


class RAG:
    def __init__(self, kb_path=KB_PATH):
        self.docs = []
        self.doc_ng = []
        self.df = Counter()
        if os.path.exists(kb_path):
            self.docs = json.load(open(kb_path, encoding="utf-8"))
        self._index()

    def _index(self):
        self.doc_ng = []
        self.df = Counter()
        for d in self.docs:
            txt = d if isinstance(d, str) else d.get("text", "")
            ng = _ngrams(txt)
            self.doc_ng.append(Counter(ng))
            for g in set(ng):
                self.df[g] += 1

    def add(self, facts):
        self.docs.extend(facts)
        self._index()
        os.makedirs(os.path.dirname(KB_PATH), exist_ok=True)
        json.dump(self.docs, open(KB_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def retrieve(self, query, k=3):
        if not self.docs:
            return []
        N = len(self.docs)
        qng = Counter(_ngrams(query))
        scores = []
        for i, dng in enumerate(self.doc_ng):
            s = 0.0
            for g, qc in qng.items():
                if g in dng:
                    idf = math.log((N + 1) / (self.df[g] + 1)) + 1
                    s += qc * idf * (1 + math.log(dng[g] + 1))
            scores.append((s, i))
        scores.sort(reverse=True)
        return [self.docs[i] if isinstance(self.docs[i], str) else self.docs[i].get("text", "")
                for s, i in scores[:k] if s > 0]

    def augment(self, messages, k=3):
        """inject retrieved facts as a system note before the last user turn"""
        q = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                c = m.get("content", "")
                q = " ".join(x.get("text", "") for x in c if isinstance(x, dict)) if isinstance(c, list) else c
                break
        facts = self.retrieve(q, k)
        if not facts:
            return messages, []
        note = "参考资料（基于这些回答，不要编造资料里没有的）：\n" + "\n".join(f"- {f}" for f in facts)
        new = list(messages)
        new.insert(0, {"role": "system", "content": note})
        return new, facts
