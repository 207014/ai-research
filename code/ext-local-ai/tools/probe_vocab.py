# -*- coding: utf-8 -*-
"""前置检查 v3：处理 itos 结构"""
import torch, json
from pathlib import Path
CK = r"C:\AI\xiaomeng成品\数字神经生长体：DN-Growth\归档\legacy-quarantine_20260907\model\lm_ckpt_best.pt"
ck = torch.load(CK, map_location="cpu", mmap=True, weights_only=False)
cfg = ck["cfg"]; vocab = ck["vocab"]
itos = vocab.get("itos") if isinstance(vocab, dict) else vocab
print("itos 类型=%s 长度=%s vocab_size=%s" % (type(itos).__name__, len(itos), vocab.get("vocab_size")))
tok2id = {}
for i, t in enumerate(itos):
    if t not in tok2id: tok2id[t] = i
print("去重后 token 数=%d" % len(tok2id))
print("前 12 个:", [str(x) for x in list(itos)[:12]])
print("末 6 个 :", [str(x) for x in list(itos)[-6:]])

SYM = list("▲●■◆★☆▼◇○□△▽")
LET = list("abcdefghijklmnopqrstuvwxyz")
CN  = list("今天天气不错会议改到下午三点服务器已经重启完毕这个函数需要重构记得更新依赖版本测试环境的数据是旧的")
res = {}
for name, chars in (("sym", SYM), ("let", LET), ("cn", CN)):
    inn = [c for c in chars if c in tok2id]
    res[name] = {"total": len(chars), "in_vocab": len(inn),
                 "missing": "".join(c for c in chars if c not in tok2id),
                 "sample_ids": {c: tok2id[c] for c in inn[:12]}}
    print("%-4s 在词表 %2d/%2d  缺失=%r" % (name, len(inn), len(chars), (res[name]["missing"] or "")[:30]))
misc = {c: tok2id.get(c) for c in "ABC0123 ()[]{}<>=> "}
print("其他:", misc)
out = {"cfg": {k: cfg.get(k) for k in cfg}, "vocab_len": len(itos),
       "first12": [str(x) for x in list(itos)[:12]], "coverage": res, "misc": misc}
Path(r"C:\本地AI\_diag\vocab_probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("已写 C:/本地AI/_diag/vocab_probe.json")
