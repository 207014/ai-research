"""v0.4 三处可疑点的算账：用词面检索当“找”的替身，在真实语料上量。

这是替身，不是学出来的核心。同一座图书馆、同样的借回预算（4 句，各带前后一句）下，回答：
  (1) 偷看当前段（第 2 遍的找法）比只看过去（因果）高估多少；
  (2) 找的频率（每句 / 每 2 句 / 每 4 句 / 每段一次）和线索长度怎样影响借回文字的覆盖；
  (3) 要不要把窗口里已有的句子排除在“找”之外；
  (4) 没训练过的随机 64 维 8 位卡片（冷启动下限）比完整词面检索差多少；
  (5) 真正有用的命中离目标多远。

指标 = “窗口之外的新内容被借回文字覆盖的比例”：
  目标句的字符三元组，去掉其前 1536 字（约 1024 token）窗口里已有的，剩下的叫新内容；
  借回的句子（含前后各一句）的三元组并集盖住其中多少。
  这是词面指标：覆盖不等于预测更准，只用来比同一替身下几种找法的相对高低。

用法：python -I proxy_retrieval_coverage.py <train.txt> <out.json> [目标段数]
"""
import sys, json, time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer

path, out = sys.argv[1], sys.argv[2]
N_SEG = int(sys.argv[3]) if len(sys.argv) > 3 else 600
SEG = 384        # 256 token * 1.5 字/token（设计取的换算，不是实测 tokenizer）
WIN = 1536       # 1024 token * 1.5
QLEN = 48        # 32 token * 1.5，In-Context RALM 里的最佳查询长度
rng = np.random.default_rng(0)

text = open(path, encoding='utf-8').read()

# ---- 切句：句末标点（。！？；）和换行，和 v0.4 一致 ----
sents, starts, ends = [], [], []
buf_start = None
for i, ch in enumerate(text):
    if ch == '\n':
        if buf_start is not None:
            sents.append(text[buf_start:i]); starts.append(buf_start); ends.append(i)
            buf_start = None
        continue
    if buf_start is None:
        buf_start = i
    if ch in '。！？；':
        sents.append(text[buf_start:i + 1]); starts.append(buf_start); ends.append(i + 1)
        buf_start = None
if buf_start is not None:
    sents.append(text[buf_start:]); starts.append(buf_start); ends.append(len(text))
starts = np.array(starts); ends = np.array(ends)
n = len(sents)

first_idx = {}
for i, s in enumerate(sents):
    first_idx.setdefault(s, i)
n_distinct = len(first_idx)
n_dup_prior = sum(1 for i, s in enumerate(sents) if first_idx[s] < i)

# ---- 卡片：tfidf = 完整词面（字 1~2 元）；sketch = 随机 64 维 8 位 ----
tf = TfidfVectorizer(analyzer='char', ngram_range=(1, 2), sublinear_tf=True, lowercase=False)
X = tf.fit_transform(sents).tocsr()
hv = HashingVectorizer(analyzer='char', ngram_range=(1, 2), n_features=2 ** 16,
                       norm='l2', alternate_sign=False, lowercase=False)
R = rng.standard_normal((2 ** 16, 64)).astype(np.float32)
C = np.asarray(hv.transform(sents) @ R, dtype=np.float32)
C /= (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
SC = 127.0 / np.abs(C).max()
C8f = np.clip(np.round(C * SC), -127, 127).astype(np.int8).astype(np.float32)

tri_cache = {}
def tri_sent(i):
    t = tri_cache.get(i)
    if t is None:
        s = sents[i]
        t = frozenset(s[k:k + 3] for k in range(len(s) - 2))
        tri_cache[i] = t
    return t

def tri_span(a, b):
    a = max(a, 0)
    return {text[k:k + 3] for k in range(a, b - 2)}

def search(variant, qtexts, bounds, k=4):
    bounds = np.asarray(bounds)
    mx = int(bounds.max())
    if variant == 'tfidf':
        S = (tf.transform(qtexts) @ X[:mx].T).toarray()
    else:
        Q = np.asarray(hv.transform(qtexts) @ R, dtype=np.float32)
        Q /= (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
        S = np.clip(np.round(Q * SC), -127, 127) @ C8f[:mx].T
    for r, b in enumerate(bounds):
        S[r, int(b):] = -1e9
    kk = min(k, int(bounds.min()))
    return np.argpartition(-S, kk - 1, axis=1)[:, :kk]

def buffer_ids(idx_row, bound):
    ids = set()
    for i in idx_row:
        for j in (i - 1, i, i + 1):
            if 0 <= j < bound:
                ids.add(int(j))
    return ids

def ids_tri(ids):
    u = set()
    for j in ids:
        u |= tri_sent(j)
    return u

STRATS = ['S1_上一段整段为线索_每段一次', 'S1s_最近48字为线索_每段一次',
          'S3_每句找', 'S3_每2句找', 'S3_每4句找',
          'S2_偷看整段_每段一次', 'S4_用目标句自己找_上限', 'R_随机']
VARIANTS = ['tfidf', 'sketch64x8']
FLAGS = ['含窗口内句子', '只在窗口外找']

acc = {(v, f, s): {'all': [], 'dup': [], 'new': []} for v in VARIANTS for f in FLAGS for s in STRATS}
per_seg = {(v, f, s): [] for v in VARIANTS for f in FLAGS for s in STRATS}
dist_hits = []          # S4 tfidf 只在窗口外找：单句即覆盖 >=30% 新内容的最佳命中离目标的距离（字）
n_targets = 0; n_dup_t = 0; n_skip = 0; n_hit_any = 0
buf_chars = []

seg_lo = int(0.2 * len(text) / SEG)
seg_hi = int(len(text) / SEG) - 1
segs = rng.choice(np.arange(seg_lo, seg_hi), size=min(N_SEG, seg_hi - seg_lo), replace=False)
t0 = time.time()
for gi, g in enumerate(segs):
    s0, s1 = g * SEG, (g + 1) * SEG
    in_seg = np.where((starts >= s0) & (starts < s1))[0]
    if len(in_seg) == 0:
        continue
    b_seg = int(np.searchsorted(ends, s0, side='right'))            # 本段开始前已结束的句子数
    tgt = []
    for jj, si in enumerate(in_seg):
        s = sents[si]
        if len(s) < 8:
            continue
        tri_t = frozenset(s[k:k + 3] for k in range(len(s) - 2))
        novel = tri_t - tri_span(starts[si] - WIN, starts[si])
        if not novel:
            n_skip += 1
            continue
        tgt.append((jj, si, novel, first_idx[s] < b_seg))
    if not tgt:
        continue
    n_targets += len(tgt); n_dup_t += sum(1 for t in tgt if t[3])

    def tail(si):
        return text[max(starts[si] - QLEN, 0):starts[si]]

    for flag in FLAGS:
        excl = (flag == '只在窗口外找')
        def bound_at(pos):          # 某个查询点（字符位置）能找的句子数
            return int(np.searchsorted(ends, (pos - WIN) if excl else s0, side='right'))
        b0 = bound_at(s0)
        if b0 < 20:
            continue
        for variant in VARIANTS:
            res = {}
            prev_seg_text = text[max(s0 - SEG, 0):s0]
            short_tail = text[max(s0 - QLEN, 0):s0]
            cur_seg_text = text[s0:s1]
            one = search(variant, [prev_seg_text, short_tail, cur_seg_text], [b0, b0, b0])
            res['S1_上一段整段为线索_每段一次'] = ('fixed', one[0], b0)
            res['S1s_最近48字为线索_每段一次'] = ('fixed', one[1], b0)
            res['S2_偷看整段_每段一次'] = ('fixed', one[2], b0)
            res['R_随机'] = ('fixed', rng.integers(0, b0, size=4), b0)
            for k, name in ((1, 'S3_每句找'), (2, 'S3_每2句找'), (4, 'S3_每4句找')):
                pts = list(range(0, len(in_seg), k))
                bs = [bound_at(starts[in_seg[p]]) for p in pts]
                if min(bs) < 20:
                    pts = [p for p, b in zip(pts, bs) if b >= 20]; bs = [b for b in bs if b >= 20]
                ix = search(variant, [tail(in_seg[p]) for p in pts], bs)
                res[name] = ('point', {p: (ix[m], bs[m]) for m, p in enumerate(pts)}, k)
            bs4 = [bound_at(starts[t[1]]) for t in tgt]
            ok4 = [m for m, b in enumerate(bs4) if b >= 20]
            ix4 = search(variant, [sents[tgt[m][1]] for m in ok4], [bs4[m] for m in ok4])
            res['S4_用目标句自己找_上限'] = ('target', {tgt[m][1]: (ix4[q], bs4[m]) for q, m in enumerate(ok4)})

            for name in STRATS:
                r = res[name]
                ca, cd, cn = [], [], []
                for (jj, si, novel, dup) in tgt:
                    if r[0] == 'fixed':
                        ids, bd = buffer_ids(r[1], r[2]), r[2]
                    elif r[0] == 'point':
                        p = (jj // r[2]) * r[2]
                        if p not in r[1]:
                            continue
                        ids = buffer_ids(r[1][p][0], r[1][p][1])
                    else:
                        if si not in r[1]:
                            continue
                        ids = buffer_ids(r[1][si][0], r[1][si][1])
                    bt = ids_tri(ids)
                    c = len(novel & bt) / len(novel)
                    ca.append(c); (cd if dup else cn).append(c)
                    if name == 'S4_用目标句自己找_上限' and variant == 'tfidf' and excl:
                        row = r[1][si][0]
                        best = max(((len(novel & tri_sent(int(i))) / len(novel), int(i)) for i in row))
                        if best[0] >= 0.3:
                            dist_hits.append(int(starts[si] - starts[best[1]]))
                        n_hit_any += 1
                a = acc[(variant, flag, name)]
                a['all'] += ca; a['dup'] += cd; a['new'] += cn
                if ca:
                    per_seg[(variant, flag, name)].append(float(np.mean(ca)))
            if variant == 'tfidf' and excl and 'point' == res['S3_每句找'][0]:
                for (ix_, b_) in list(res['S3_每句找'][1].values())[:3]:
                    buf_chars.append(sum(len(sents[j]) for j in buffer_ids(ix_, b_)))
    if (gi + 1) % 50 == 0:
        print(f'{gi + 1}/{len(segs)} 段, {time.time() - t0:.0f}s', flush=True)

def stat(a):
    return {'n': len(a), 'mean': float(np.mean(a)) if a else None}

hist = {}
edges = [(0, 3000), (3000, 10000), (10000, 50000), (50000, 200000), (200000, 10 ** 9)]
for lo, hi in edges:
    hist[f'{lo}-{hi}字'] = int(sum(1 for d in dist_hits if lo <= d < hi))

report = {
    'file': 'work/world_v2/train.txt', 'chars': len(text), 'sentences': n, 'distinct_sentences': n_distinct,
    'sentences_with_exact_earlier_copy': n_dup_prior,
    'params': {'SEG_chars': SEG, 'WIN_chars': WIN, 'QLEN_chars': QLEN, 'target_segments_requested': int(N_SEG)},
    'scored_target_sentences': n_targets, 'of_which_exact_copy_in_library': n_dup_t,
    'skipped_no_novel_content': n_skip,
    'avg_buffer_chars_12_sentences': float(np.mean(buf_chars)) if buf_chars else None,
    'S4_tfidf_outside_window_targets': n_hit_any,
    'S4_useful_hit_distance_hist': hist,
    'results': {},
}
for v in VARIANTS:
    for f in FLAGS:
        for s in STRATS:
            a = acc[(v, f, s)]
            ps = np.array(per_seg[(v, f, s)])
            d = stat(a['all'])
            d['se_across_segments'] = float(ps.std(ddof=1) / np.sqrt(len(ps))) if len(ps) > 1 else None
            d['exact_copy_in_library'] = stat(a['dup']); d['no_exact_copy'] = stat(a['new'])
            report['results'][f'{v}|{f}|{s}'] = d
json.dump(report, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('done', round(time.time() - t0), 's; scored', n_targets, 'dup_in_lib', n_dup_t)
