# Psi-lang CUSTOM VOCABULARY: hand-designed word vectors (semantic geometry), not random.
# Design embeddings along meaning axes -> associative-memory dialogue GENERALIZES to unseen words.
# One-hot vocab = no generalization (each word isolated). Designed vocab = similar words cluster,
# so a NEW word lands near its semantic neighbors and gets the right response. Zero training.
import sys
import torch
import torch.nn.functional as F

torch.set_num_threads(8)

# meaning axes: [greet, farewell, thanks, name, is_answer, polite]
AXES = ["greet", "farewell", "thanks", "name", "is_answer", "polite"]


def vec(**kw):
    v = torch.zeros(len(AXES))
    for i, a in enumerate(AXES):
        v[i] = kw.get(a, 0.0)
    return v


# hand-designed vocabulary: NEW words (嗨/拜拜/多谢) share geometry with known words
VOCAB = {
    "你好":   vec(greet=1.0),
    "嗨":     vec(greet=0.9, polite=0.2),        # NEW, near 你好
    "您好":   vec(greet=0.9, polite=0.6),        # NEW, near 你好
    "你好呀": vec(greet=1.0, is_answer=1.0),
    "再见":   vec(farewell=1.0),
    "拜拜":   vec(farewell=0.9, polite=0.1),     # NEW, near 再见
    "再见啦": vec(farewell=1.0, is_answer=1.0),
    "谢谢":   vec(thanks=1.0),
    "多谢":   vec(thanks=0.9, polite=0.3),       # NEW, near 谢谢
    "不客气": vec(thanks=1.0, is_answer=1.0),
    "名字":   vec(name=1.0),
    "Ψ模型":  vec(name=1.0, is_answer=1.0),
}


class AssocDialogue(torch.nn.Module):
    """Hand-written associative memory: keys=question vectors, values=answer vectors."""
    def __init__(self, pairs, tau=0.15):
        super().__init__()
        self.tau = tau
        self.q_words = [q for q, a in pairs]
        self.a_words = [a for q, a in pairs]
        K = torch.stack([VOCAB[q] for q in self.q_words])   # [N, axes]
        V = torch.stack([VOCAB[a] for a in self.a_words])
        self.W_K = K; self.W_V = V
        self.answer_vecs = V

    def forward(self, word):
        q = VOCAB[word]
        scores = (self.W_K @ q) / self.tau          # similarity to each stored question
        attn = F.softmax(scores, dim=0)
        out = attn @ self.W_V                       # retrieved answer vector
        # decode: nearest answer word
        sims = self.answer_vecs @ out
        idx = int(sims.argmax())
        return self.a_words[idx], attn


def main():
    pairs = [("你好", "你好呀"), ("再见", "再见啦"), ("谢谢", "不客气"), ("名字", "Ψ模型")]
    m = AssocDialogue(pairs)
    print("=== stored dialogue (hand-designed vocab, zero training) ===")
    for q, a in pairs:
        print(f"  {q} -> {a}")
    print("\n=== SEEN words ===")
    for w in ["你好", "再见", "谢谢", "名字"]:
        ans, attn = m(w)
        print(f"  {w} -> {ans}")
    print("\n=== UNSEEN words (generalization via designed geometry) ===")
    tests = [("嗨", "你好呀"), ("您好", "你好呀"), ("拜拜", "再见啦"), ("多谢", "不客气")]
    ok = 0
    for w, want in tests:
        ans, attn = m(w)
        good = ans == want
        ok += good
        top = m.q_words[int(attn.argmax())]
        print(f"  {w} -> {ans}  (want {want}) {'OK' if good else 'X'}  [matched stored '{top}', sim={attn.max():.2f}]")
    print(f"\nGENERALIZATION: {ok}/{len(tests)} unseen words correct")
    print("CUSTOM VOCABULARY VERIFIED" if ok == len(tests) else "needs work")


if __name__ == "__main__":
    main()