# Audit-only: replicate llama.cpp qwen4 (QWEN35 pre) tokenization to verify
# prefix token count vs the 470/487 dump length difference. Read-only wrt project data.
# Writes one small tool-input file: audit_pref_tokens.json (token ids + line/rep map).
import json
import re
import struct
import sys
from pathlib import Path

GGUF = Path(r"C:\aimodels\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
UDATA = Path(r"C:\aimodels\llama.cpp\src\unicode-data.cpp")
OUT = Path(r"C:\权重研究\tmp_psi\audit_pref_tokens.json")

LINES = [
    "17 + 28 = ", "9 × 8 = ", "100 - 37 = ", "144 ÷ 12 = ", "256 ÷ 16 = ",
    "中国的首都是", "法国的首都是", "日本的首都是", "水的化学式是", "光速约为每秒",
    "熊猫吃", "老虎吃", "兔子吃", "苹果是", "天空是",
    "如果所有的猫都是动物，咪咪是一只猫，那么咪咪是",
    "小明有5个苹果，吃了2个，又买了3个，现在他有",
    "def add(a, b):\n    return a + b\n\nprint(add(3, 4))  # 输出",
    "把「你好」翻译成英文：", "一年有", "一周有", "三角形有",
]
TEXT = "\n".join(LINES * 3)
PREFIX = "你是一个简洁的助手。请直接给出答案，不要解释，不要客套。\n\n"


def read_gguf_vocab(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    struct.unpack("<I", f.read(4))
    n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

    def rd_str():
        n, = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8")

    def rd_val(t, keep):
        if t == 0: return struct.unpack("<B", f.read(1))[0]
        if t == 1: return struct.unpack("<b", f.read(1))[0]
        if t == 2: return struct.unpack("<H", f.read(2))[0]
        if t == 3: return struct.unpack("<h", f.read(2))[0]
        if t == 4: return struct.unpack("<I", f.read(4))[0]
        if t == 5: return struct.unpack("<i", f.read(4))[0]
        if t == 6: return struct.unpack("<f", f.read(4))[0]
        if t == 7: return struct.unpack("<?", f.read(1))[0]
        if t == 8: return rd_str()
        if t == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            if keep:
                return [rd_val(et, True) for _ in range(n)]
            if et == 8:
                for _ in range(n): rd_str()
            else:
                sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
                f.seek(n * sz, 1)
            return None
        if t == 10: return struct.unpack("<Q", f.read(8))[0]
        if t == 11: return struct.unpack("<q", f.read(8))[0]
        if t == 12: return struct.unpack("<d", f.read(8))[0]
        raise ValueError(t)

    tokens = merges = None
    meta = {}
    for _ in range(n_kv):
        k = rd_str()
        t, = struct.unpack("<I", f.read(4))
        keep = k in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges")
        v = rd_val(t, keep)
        if k == "tokenizer.ggml.tokens": tokens = v
        elif k == "tokenizer.ggml.merges": merges = v
        elif keep is False and v is not None: meta[k] = v
    return tokens, merges, meta


def load_flags():
    src = UDATA.read_text(encoding="utf-8")
    blk = src.split("unicode_ranges_flags = {", 1)[1].split("};", 1)[0]
    pairs = [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{0x([0-9A-Fa-f]+),\s*0x([0-9A-Fa-f]+)\}", blk)]
    starts = [p[0] for p in pairs]
    wblk = src.split("unicode_set_whitespace = {", 1)[1].split("};", 1)[0]
    ws = {int(a, 16) for a in re.findall(r"0x([0-9A-Fa-f]+)", wblk)}
    import bisect
    def flags(cp):
        i = bisect.bisect_right(starts, cp) - 1
        f = pairs[i][1] if i >= 0 else 0x0001
        if cp in ws:
            f |= 0x0100
        return f
    return flags


NUMBER, LETTER, MARK, WS = 0x0002, 0x0004, 0x0010, 0x0100
OOR = 0xFFFFFFFF


def pretokenize(text, flags):
    # exact port of unicode_regex_split_custom_qwen35 (unicode.cpp:766), one segment
    cpts = [ord(c) for c in text]
    ini, end = 0, len(cpts)
    out = []
    prev_end = ini

    def cpt(p):
        return cpts[p] if ini <= p < end else OOR

    def fl(p):
        return flags(cpts[p]) if ini <= p < end else 0

    def add(e):
        nonlocal prev_end
        if e > prev_end:
            out.append((prev_end, e))
        n = e - prev_end
        prev_end = e
        return n

    pos = ini
    while pos < end:
        c = cpt(pos)
        f = fl(pos)
        if c == 0x27 and pos + 1 < end:  # '
            n1 = cpt(pos + 1)
            n1l = ord(chr(n1).lower()) if n1 != OOR else OOR
            if n1l in (ord('s'), ord('t'), ord('m'), ord('d')):
                pos += add(pos + 2); continue
            if pos + 2 < end:
                n2 = cpt(pos + 2)
                n2l = ord(chr(n2).lower()) if n2 != OOR else OOR
                if (n1l == ord('r') and n2l == ord('e')) or (n1l == ord('v') and n2l == ord('e')) or (n1l == ord('l') and n2l == ord('l')):
                    pos += add(pos + 3); continue
        if not (c == 13 or c == 10 or (f & NUMBER)):
            if (f & LETTER) or (f & MARK) or (fl(pos + 1) & MARK) or (fl(pos + 1) & LETTER):
                pos += 1
                while fl(pos) & (LETTER | MARK):
                    pos += 1
                add(pos); continue
        if f & NUMBER:
            pos += 1
            add(pos); continue
        f2 = fl(pos + 1) if c == 0x20 else f
        if not (f2 & (WS | LETTER | MARK | NUMBER)) and f2 != 0:
            pos += 1 if c == 0x20 else 0
            while not (f2 & (WS | LETTER | MARK | NUMBER)) and f2 != 0:
                pos += 1
                f2 = fl(pos)
            c2 = cpt(pos)
            while c2 == 13 or c2 == 10:
                pos += 1
                c2 = cpt(pos)
            add(pos); continue
        nw = 0
        last_rn = 0
        while fl(pos + nw) & WS:
            if cpt(pos + nw) in (13, 10):
                last_rn = pos + nw + 1
            nw += 1
        if last_rn > 0:
            pos = last_rn
            add(pos); continue
        if nw > 1 and cpt(pos + nw) != OOR:
            pos += nw - 1
            add(pos); continue
        if nw > 0:
            pos += nw
            add(pos); continue
        pos += 1
        add(pos)
    return ["".join(chr(c) for c in cpts[a:b]) for a, b in out], out


def bytes_to_unicode():
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def bpe_word(enc, ranks, vocab):
    # exact linked-list + heap merge as llm_tokenizer_bpe_session::tokenize
    import heapq
    if enc in vocab:  # ignore_merges shortcut (llama-vocab.cpp:740)
        return [enc]
    sym = list(enc)
    n = len(sym)
    if n == 1:
        return sym
    prev = [i - 1 for i in range(n)]
    nxt = [i + 1 if i + 1 < n else -1 for i in range(n)]
    size = [len(s) for s in sym]
    heap = []

    def push(l, r):
        if l == -1 or r == -1:
            return
        rk = ranks.get((sym[l], sym[r]))
        if rk is None:
            return
        heapq.heappush(heap, (rk, l, r, size[l] + size[r]))

    for i in range(n - 1):
        push(i, i + 1)
    while heap:
        rk, l, r, tot = heapq.heappop(heap)
        if size[l] == 0 or size[r] == 0 or size[l] + size[r] != tot:
            continue
        sym[l] = sym[l] + sym[r]
        size[l] += size[r]
        size[r] = 0
        nxt[l] = nxt[r]
        if nxt[r] >= 0:
            prev[nxt[r]] = l
        push(prev[l], l)
        push(l, nxt[l])
    return [sym[i] for i in range(n) if size[i] > 0]


def tokenize(text, flags, ranks, vocab, b2u):
    words, spans = pretokenize(text, flags)
    ids = []
    tok_spans = []
    for w, (a, b) in zip(words, spans):
        enc = "".join(b2u[ch] for ch in w.encode("utf-8"))
        pieces = bpe_word(enc, ranks, vocab)
        for p in pieces:
            if p in vocab:
                ids.append(vocab[p])
                tok_spans.append((a, b))
            else:
                for ch in p:
                    ids.append(vocab[ch])
                    tok_spans.append((a, b))
    return ids, tok_spans


def audit_life_boundaries(report):
    from collections import Counter
    import hashlib
    import numpy as np

    sys.path.insert(0, r"D:\研究\life")
    from life.model.vocab import BPEVocab, BYTE0, FIRST_CHAR, SPECIALS
    from emb_correct_transfer import build_token_mapping, byte_decoder, read_source_tokens

    report = Path(report)
    if report.exists() or not report.parent.is_dir():
        raise ValueError("Report must be a new file under an existing directory")
    tokens, merges, meta = read_gguf_vocab(GGUF)
    if meta.get("tokenizer.ggml.model") != "gpt2" or meta.get("tokenizer.ggml.pre") != "qwen4":
        raise ValueError("This source tokenizer replica requires gpt2/qwen4 metadata")
    verified_tokens, kinds = read_source_tokens(GGUF)
    if tokens != verified_tokens:
        raise ValueError("GGUF readers disagree on token identities")
    vocab = {t: i for i, (t, kind) in enumerate(zip(tokens, kinds)) if kind in (1, 6)}
    ranks = {}
    for i, merge in enumerate(merges):
        sep = merge.find(" ", 1)
        if sep < 0:
            raise ValueError("Malformed source merge")
        ranks.setdefault((merge[:sep], merge[sep + 1:]), i)
    flags, b2u, decoder = load_flags(), bytes_to_unicode(), byte_decoder()
    target_path = Path(r"D:\研究\life\vocab\bpe_32k\vocab.json")
    life = BPEVocab.from_file(target_path)
    mapping, _, _ = build_token_mapping(life.tokens, life.t2i, life.size, BYTE0, FIRST_CHAR, tokens, kinds)

    def encode_source(text):
        return tokenize(text, flags, ranks, vocab, b2u)[0]

    def source_bytes(ids):
        return [bytes(decoder[c] for c in tokens[i]) for i in ids]

    def target_bytes(ids):
        return [(SPECIALS[i].encode("utf-8") if i < BYTE0 else bytes([i - BYTE0]) if i < FIRST_CHAR
                 else life.tokens[i - FIRST_CHAR].encode("utf-8")) for i in ids]

    def boundaries(pieces):
        result, end = {0}, 0
        for piece in pieces:
            end += len(piece)
            result.add(end)
        return result

    texts = ["中国的首都是北京。", "France", "hello world", " hello", "can't won't we're",
             "12345 3.14159", "a\r\nb\n\n", "数学与代码", "naïve café e\u0301", "𠮷野家",
             "def add(a, b):\n    return a + b", "<外>你好<止><自><说>"]
    cases = []
    for text in texts:
        source_ids, life_ids = encode_source(text), life.encode(text)
        sb, lb = source_bytes(source_ids), target_bytes(life_ids)
        raw = text.encode("utf-8")
        if b"".join(sb) != raw or b"".join(lb) != raw:
            raise ValueError(f"Tokenizer did not preserve bytes for {text!r}")
        s_bounds, l_bounds = boundaries(sb), boundaries(lb)
        cuts = []
        for cut in range(1, len(text)):
            cuts.append({"character_offset": cut,
                         "source_ids_change": encode_source(text[:cut]) + encode_source(text[cut:]) != source_ids,
                         "life_ids_change": life.encode(text[:cut]) + life.encode(text[cut:]) != life_ids})
        control = any(i < BYTE0 for i in life_ids)
        mapped = [int(mapping[i]) for i in life_ids]
        cases.append({"text": text, "source_ids_plain_text": source_ids, "life_ids": life_ids,
                      "life_row_mapped_source_ids": mapped, "bytes_preserved": True,
                      "control_protocol_comparable": not control,
                      "mapped_sequence_equals_source_tokenizer": mapped == source_ids if not control else None,
                      "source_only_byte_boundaries": sorted(s_bounds - l_bounds),
                      "life_only_byte_boundaries": sorted(l_bounds - s_bounds),
                      "split_boundary_changes": cuts})
    lengths, examples = Counter(), []
    for i in np.flatnonzero(mapping[FIRST_CHAR:] < 0):
        text = life.tokens[int(i)]
        ids = encode_source(text)
        if b"".join(source_bytes(ids)) != text.encode("utf-8"):
            raise ValueError("Unmatched token lost bytes")
        lengths[len(ids)] += 1
        if len(examples) < 12:
            examples.append({"life_id": FIRST_CHAR + int(i), "text": text, "source_ids_in_isolation": ids})
    controls = {key: value for key, value in meta.items()
                if key.startswith("tokenizer.") and (key.endswith("_token_id") or key.endswith("_token"))}
    template = meta.get("tokenizer.chat_template", "")
    result = {
        "schema": "psi-token-boundary-audit/v1", "source_model": meta["tokenizer.ggml.model"],
        "source_pre": meta["tokenizer.ggml.pre"], "source_ignore_merges": True,
        "source_encoder": "Existing local Python replica of llama.cpp QWEN35 pretokenization plus qwen4 ignore_merges",
        "native_tokenizer_parity_verified_this_run": False,
        "source_special_handling": "Plain text only; source control tokens excluded, BOS/EOS/template not inserted",
        "source_control_metadata": controls, "source_chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "target_vocab_sha256": hashlib.sha256(target_path.read_bytes()).hexdigest(),
        "cases": cases, "unmatched_content_count": sum(lengths.values()),
        "unmatched_isolated_source_token_counts": dict(sorted(lengths.items())), "unmatched_examples": examples,
        "scope": "Tokenizer byte identity and step-boundary evidence, not a state-transfer or output-probability compiler",
        "model_executed": False, "checkpoint_modified": False,
    }
    with report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"cases": len(cases), "all_byte_roundtrips": True,
                      "sequence_identity": [c["text"] for c in cases if c["mapped_sequence_equals_source_tokenizer"]],
                      "unmatched_content": sum(lengths.values()), "isolated_source_lengths": dict(sorted(lengths.items()))},
                     ensure_ascii=False), flush=True)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--contract-report":
        return audit_life_boundaries(sys.argv[2])
    tokens, merges, meta = read_gguf_vocab(GGUF)
    print("vocab", len(tokens), "merges", len(merges), "add_bos", meta.get("tokenizer.ggml.add_bos_token"), flush=True)
    vocab = {}
    for i, t in enumerate(tokens):
        if t not in vocab:
            vocab[t] = i
    ranks = {}
    for i, m in enumerate(merges):
        sep = m.find(" ", 1)
        key = (m[:sep], m[sep + 1:])
        if key not in ranks:
            ranks[key] = i
    flags = load_flags()
    b2u = bytes_to_unicode()

    raw_ids, raw_spans = tokenize(TEXT, flags, ranks, vocab, b2u)
    ins_ids, ins_spans = tokenize(PREFIX + TEXT, flags, ranks, vocab, b2u)
    pre_ids, _ = tokenize(PREFIX, flags, ranks, vocab, b2u)
    print("raw tokens:", len(raw_ids), " instructed tokens:", len(ins_ids), " prefix-alone tokens:", len(pre_ids), flush=True)
    print("dump ne says 470 / 487; diff =", len(ins_ids) - len(raw_ids), flush=True)

    # token-identity alignment: find offsets where instructed[o:o+len(raw)] == raw
    ident = [o for o in range(len(ins_ids) - len(raw_ids) + 1) if ins_ids[o:o + len(raw_ids)] == raw_ids]
    print("token-identity offsets:", ident, flush=True)
    off = ident[0] if ident else None
    if off is not None:
        print("prefix tokens in context:", off, " prefix-alone == in-context prefix:", pre_ids == ins_ids[:off], flush=True)
        print("boundary decode instructed[off-3:off+3]:", [tokens[t] for t in ins_ids[off - 3:off + 3]], flush=True)
        print("boundary decode raw[:3]:", [tokens[t] for t in raw_ids[:3]], flush=True)

    # map each raw token to (line, rep, within-line index) via char spans
    line_char = []
    pos = 0
    for rep in range(3):
        for li, ln in enumerate(LINES):
            line_char.append((pos, pos + len(ln), li, rep))
            pos += len(ln)
            if not (rep == 2 and li == len(LINES) - 1):
                pos += 1  # "\n"
    mapping = []
    for (a, b) in raw_spans:
        hit = None
        for (s, e, li, rep) in line_char:
            if s <= a < e:
                hit = (li, rep)
                break
        if hit is None:  # newline between lines -> attach to previous line
            prev = max((lc for lc in line_char if lc[1] <= a), key=lambda lc: lc[1])
            hit = (prev[2], prev[3])
        mapping.append(hit)
    per = {}
    for idx, (li, rep) in enumerate(mapping):
        per.setdefault((li, rep), []).append(idx)
    counts = [len(per[(li, rep)]) for rep in range(3) for li in range(len(LINES))]
    same = all(per[(li, 0)] and len(per[(li, 0)]) == len(per[(li, 1)]) == len(per[(li, 2)]) for li in range(len(LINES)))
    ids_same = all([raw_ids[i] for i in per[(li, 0)]] == [raw_ids[i] for i in per[(li, 1)]] == [raw_ids[i] for i in per[(li, 2)]] for li in range(len(LINES)))
    print("tokens per line (rep0):", [len(per[(li, 0)]) for li in range(len(LINES))], flush=True)
    print("per-rep token counts identical:", same, " per-rep token ids identical:", ids_same, flush=True)
    print("sum mapped:", sum(counts), flush=True)

    OUT.write_text(json.dumps({
        "raw_ids": raw_ids, "instructed_ids": ins_ids, "identity_offset": off,
        "prefix_alone_ids": pre_ids,
        "map_line_rep": mapping,
        "per_line_rep_positions": {f"{li},{rep}": per[(li, rep)] for rep in range(3) for li in range(len(LINES))},
    }), encoding="utf-8")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()