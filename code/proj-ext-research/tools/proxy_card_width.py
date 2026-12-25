"""卡片宽度扫描：没训练过的随机卡片，宽度对“每句找”的覆盖有多大影响。

和 proxy_retrieval_coverage.py 同一套语料、切句、指标；只量三种找法：
  S3_每句找（线索 = 目标句之前最近 48 字，只在窗口外找）、S4（线索 = 目标句自己，上限）、R（随机）。
卡片 = 字 1~2 元哈希词袋 → 随机高斯投影到 D 维 → 每维 8 位。
D = 0 表示不压缩的完整 tf-idf（对照）。

用法：python -I proxy_card_width.py <train.txt> <out.json> [目标段数]
"""
import sys, json, time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer

path, out = sys.argv[1], sys.argv[2]
N_SEG = int(sys.argv[3]) if len(sys.argv) > 3 else 250
SEG, WIN, QLEN = 384, 1536, 48
DIMS = [0, 64, 128, 256, 512, 1024]
rng = np.random.default_rng(0)
text = open(path, encoding='utf-8').read()

sents, starts, ends = [], [], []
b = None
for i, ch in enumerate(text):
    if ch == '\n':
        if b is not None:
            sents.append(text[b:i]); starts.append(b); ends.append(i); b = None
        continue
    if b is None:
        b = i
    if ch in '。！？；':
        sents.append(text[b:i + 1]); starts.append(b); ends.append(i + 1); b = None
if b is not None:
    sents.append(text[b:]); starts.append(b); ends.append(len(text))
starts = np.array(starts); ends = np.array(ends)

tf = TfidfVectorizer(analyzer='char', ngram_range=(1, 2), sublinear_tf=True, lowercase=False)
X = tf.fit_transform(sents).tocsr()
hv = HashingVectorizer(analyzer='char', ngram_range=(1, 2), n_features=2 ** 16, norm='l2',
                       alternate_sign=False, lowercase=False)
H = hv.transform(sents).tocsr()
Rs = {d: rng.standard_normal((2 ** 16, d)).astype(np.float32) for d in DIMS if d}
cards = {}
for d, Rm in Rs.items():
    C = np.asarray(H @ Rm, dtype=np.float32)
    C /= (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
    sc = 127.0 / np.abs(C).max()
    cards[d] = (np.clip(np.round(C * sc), -127, 127).astype(np.float32), sc)

tri_cache = {}
def tri_sent(i):
    t = tri_cache.get(i)
    if t is None:
        s = sents[i]; t = frozenset(s[k:k + 3] for k in range(len(s) - 2)); tri_cache[i] = t
    return t
def tri_span(a, bb):
    a = max(a, 0); return {text[k:k + 3] for k in range(a, bb - 2)}

def search(d, qtexts, bounds, k=4):
    bounds = np.asarray(bounds); mx = int(bounds.max())
    if d == 0:
        S = (tf.transform(qtexts) @ X[:mx].T).toarray()
    else:
        Q = np.asarray(hv.transform(qtexts) @ Rs[d], dtype=np.float32)
        Q /= (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
        C, sc = cards[d]
        S = np.clip(np.round(Q * sc), -127, 127) @ C[:mx].T
    for r, bd in enumerate(bounds):
        S[r, int(bd):] = -1e9
    kk = min(k, int(bounds.min()))
    return np.argpartition(-S, kk - 1, axis=1)[:, :kk]

def buf_tri(row, bound):
    ids = set()
    for i in row:
        for j in (i - 1, i, i + 1):
            if 0 <= j < bound:
                ids.add(int(j))
    u = set()
    for j in ids:
        u |= tri_sent(j)
    return u

acc = {(d, s): [] for d in DIMS for s in ('S3', 'S4')}
accR = []
segs = rng.choice(np.arange(int(0.2 * len(text) / SEG), int(len(text) / SEG) - 1), size=N_SEG, replace=False)
t0 = time.time()
for gi, g in enumerate(segs):
    s0, s1 = g * SEG, (g + 1) * SEG
    in_seg = np.where((starts >= s0) & (starts < s1))[0]
    tgt = []
    for si in in_seg:
        s = sents[si]
        if len(s) < 8:
            continue
        nov = frozenset(s[k:k + 3] for k in range(len(s) - 2)) - tri_span(starts[si] - WIN, starts[si])
        if nov:
            tgt.append((si, nov))
    if not tgt:
        continue
    bnd = [int(np.searchsorted(ends, starts[si] - WIN, side='right')) for si, _ in tgt]
    keep = [m for m, bd in enumerate(bnd) if bd >= 20]
    if not keep:
        continue
    q3 = [text[max(starts[tgt[m][0]] - QLEN, 0):starts[tgt[m][0]]] for m in keep]
    q4 = [sents[tgt[m][0]] for m in keep]
    bs = [bnd[m] for m in keep]
    for d in DIMS:
        i3 = search(d, q3, bs); i4 = search(d, q4, bs)
        for q, m in enumerate(keep):
            nov = tgt[m][1]
            acc[(d, 'S3')].append(len(nov & buf_tri(i3[q], bs[q])) / len(nov))
            acc[(d, 'S4')].append(len(nov & buf_tri(i4[q], bs[q])) / len(nov))
    for q, m in enumerate(keep):
        accR.append(len(tgt[m][1] & buf_tri(rng.integers(0, bs[q], size=4), bs[q])) / len(tgt[m][1]))
    if (gi + 1) % 50 == 0:
        print(gi + 1, round(time.time() - t0), 's', flush=True)

rep = {'segments': int(N_SEG), 'targets': len(accR), 'random_floor': float(np.mean(accR)), 'by_dim': {}}
for d in DIMS:
    a3 = np.array(acc[(d, 'S3')]); a4 = np.array(acc[(d, 'S4')])
    rep['by_dim'][str(d) if d else 'full_tfidf'] = {
        'S3_每句找': float(a3.mean()), 'S3_se': float(a3.std(ddof=1) / np.sqrt(len(a3))),
        'S4_上限': float(a4.mean()), 'S4_se': float(a4.std(ddof=1) / np.sqrt(len(a4)))}
json.dump(rep, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('done', round(time.time() - t0), 's')
