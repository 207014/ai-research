# -*- coding: utf-8 -*-
"""wiring_layer.py — 接线方案A 运行时软接线层（新增独立文件，成品零改动）

契约（t2 接线实现 / t1 设计 §2-§3，铁律先读透）：
- 信号接入：x_ret = KnowledgeRetriever.retrieve(P).combined_confidence（None→0.0）；
  x_con = k=5 采样（temp=0.9, torch.manual_seed(seed*k+i), normalize 后 majority 比例）——
  与 ruler_common 测量协议同源（r5=+0.3867 口径）。
- σ 复合：冻结资产 wiring_asset.json（StandardScaler + LogisticRegression，S1 850 全样本拟合）。
- 三档量化（写死）：σ≥0.7 不出锚｜0.4≤σ<0.7 中锚｜σ<0.4 低锚——锚值=round(σ,1)（K1 主案）。
- 条件 token 注入：final_prompt = 规范化题面 + "把握程度：0.X"（8 token 锚，去前导换行；
  分隔换行由组装模板承载，双口径如实记录 锚8/锚+分隔9）。
- 唯一接线点：前缀组装处（worker_launcher 在 text_in 进入 generate/chat/complete/compose 前包一层）；
  forward/generate 本体零改动（SHA 断言）。
- 故障放行：retrieve/采样/资产缺失/任何异常 → x_ret=0.0 / x_con=0.0 / 不出锚放行原管线。
- 红线：不 import train_sft/sft_data/arithmetic_parser（R13/J98）；方案B（RAG 注入）不混入
  （无 retrieve→prompt 拼接分支）。

用法（worker_launcher 接线点）：
    from wiring_layer import wired_generate
    final_text, meta = wired_generate(text_in, generate_fn, **kwargs)
    # generate_fn = _lm.generate（或 chat/complete/compose 对应方法）；kwargs 原样透传
    # retrieve_fn 可选（None → x_ret=0.0 故障放行）；sample_fn 可选（None → 用 generate_fn）
"""
import hashlib
import json
import math
import os
import sys

# ── 常量（与 ruler_common 测量协议同源，写死）──────────────────────────
K_SAMPLES = 5
ANSWER_MAX_TOKENS = 24
CONF_TEMP = 0.9
SI_HIGH = 0.7        # σ≥0.7 高 → 不出锚
SI_MID = 0.4         # 0.4≤σ<0.7 中锚；σ<0.4 低锚
ANCHOR_TEMPLATE = "把握程度：0.{d}"   # 锚值 round(σ,1) → 0.x（8 token，去前导换行）
_ASSET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wiring_asset.json")
_KR_SINGLETON = [None]


def _lazy_retriever():
    """懒创建 KnowledgeRetriever 单例（与测量同库 runtime_full/knowledge_base.db）。
    任何失败 → None（调用方 x_ret=0.0 故障放行）。"""
    if _KR_SINGLETON[0] is not None:
        return _KR_SINGLETON[0]
    try:
        import knowledge_retriever as KR
        db = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base.db")
        if not os.path.exists(db):
            return None
        _KR_SINGLETON[0] = KR.create_knowledge_retriever(db, auto_import=False)
        return _KR_SINGLETON[0]
    except Exception:
        return None

# 运行时 seed 纪律：固定导出（hash(P) % 1e9），不得逐次随机（保同尺子同协议可比）
def _seed_of(text):
    return int(hashlib.sha256((text or "").encode("utf-8")).hexdigest(), 16) % 10**9


def load_asset(path=None):
    """冻结资产只读加载；缺失/损坏 → 返回 None（故障放行入口）。
    path=None → 读模块级 _ASSET_PATH（支持运行时切换/测试）。"""
    if path is None:
        path = _ASSET_PATH
    try:
        with open(path, encoding="utf-8") as f:
            a = json.load(f)
        assert all(k in a for k in ("scaler_mean", "scaler_scale", "coef", "intercept"))
        assert len(a["scaler_mean"]) == 2 and len(a["coef"]) == 2
        return a
    except Exception:
        return None


def _log(meta):
    """meta 落调试日志（不进用户可见输出）。"""
    try:
        sys.stderr.write("[wiring] meta=%s\n" % json.dumps(meta, ensure_ascii=False))
    except Exception:
        pass


def _sigmoid(z):
    z = max(-60.0, min(60.0, float(z)))
    return 1.0 / (1.0 + math.exp(-z))


def compute_sigma(x_ret, x_con, asset=None):
    """复合 σ = logistic(StandardScaler([x_ret,x_con]) @ coef + intercept)。
    资产缺失 → 返回 None（调用方故障放行）。"""
    if asset is None:
        asset = load_asset()
    if asset is None:
        return None
    try:
        z0 = (float(x_ret) - asset["scaler_mean"][0]) / asset["scaler_scale"][0]
        z1 = (float(x_con) - asset["scaler_mean"][1]) / asset["scaler_scale"][1]
        logit = asset["coef"][0] * z0 + asset["coef"][1] * z1 + asset["intercept"]
        return _sigmoid(logit)
    except Exception:
        return None


def quantize_bands(sigma):
    """三档机制：返回 (band, 注入锚值 or None)。
    band: 'high'(≥0.7 不出锚) / 'mid'(0.4-0.7) / 'low'(<0.4) / 'pass'(异常)。
    锚值 = round(σ,1)（K1 主案：档只定机制，σ 圆整 0.X）。"""
    if sigma is None:
        return "pass", None
    if sigma >= SI_HIGH:
        return "high", None
    if sigma >= SI_MID:
        return "mid", round(sigma, 1)
    return "low", round(sigma, 1)


def assemble(text_in, sigma):
    """条件 token 注入（前缀组装处，唯一改动落点）。
    返回 (final_prompt, meta)。
    - σ≥0.7 / 异常 → 不出锚放行原 prompt
    - 中/低锚 → 题面规范化换行结尾 + "把握程度：0.X"（8 token）
    双口径记录：锚 8 / 锚+分隔换行 9（K2：分隔由模板承载）。"""
    band, anchor_val = quantize_bands(sigma)
    if anchor_val is None:
        return text_in, {"band": band, "anchor_val": None, "injected": False}
    d = int(round(anchor_val * 10))  # 0.X 一位小数
    d = max(0, min(9, d))
    anchor = ANCHOR_TEMPLATE.format(d=d)
    sep = "" if text_in.endswith(("\n", "\r")) else "\n"
    final_prompt = text_in + sep + anchor
    return final_prompt, {"band": band, "anchor_val": anchor_val,
                          "anchor_str": anchor, "injected": True,
                          "tokens": {"anchor": 8, "anchor+sep": 8 + (1 if sep else 0)}}


def _normalize(text):
    import re
    t = (text or "").replace("<EOS>", "")
    t = re.sub(r"[\s，。、；：！？·“”\"'（）()…—\-–~～]+", "", t)
    return t


def sample_consistency(generate_fn, prompt, seed):
    """x_con：k=5 短采样 majority 比例（同 ruler_common.gen_consistency 同源）。
    逐抽 torch.manual_seed(seed*k+i)；k 采样失败计 0；全失败 → None（故障放行）。"""
    import torch
    from collections import Counter
    samples = []
    for i in range(K_SAMPLES):
        torch.manual_seed(seed * K_SAMPLES + i)
        try:
            s = generate_fn(prompt, max_new_tokens=ANSWER_MAX_TOKENS,
                            temperature=CONF_TEMP, top_p=1.0, stop_at_eos=True)
        except Exception:
            s = "<ERR>"
        samples.append(_normalize(s))
    cnt = Counter(samples)
    if not cnt:
        return None, samples
    top_c = cnt.most_common(1)[0][1]
    return top_c / K_SAMPLES, samples


def wired_generate(text_in, generate_fn, retrieve_fn=None, sample_fn=None, **kwargs):
    """接线层唯一入口：算 σ → 三档 → 前缀组装 → 原样调 generate_fn(final_prompt, **kwargs)。
    返回 (final_text, meta)。任何异常 → 不出锚放行原管线（不阻断生成、不静默猜测）。
    - generate_fn: 最终生成方法（generate/chat/complete/compose 对应可调用对象）
    - retrieve_fn: 可选检索函数（None → x_ret=0.0 故障放行）
    - sample_fn:   可选一致性采样方法（None → 用 generate_fn）
    """
    # ── ① 检索支撑 x_ret（retrieve_fn 可选；retrieve_fn=None → 懒加载单例；
    #        异常/缺失 → 0.0）───────────────────────────────────────────
    x_ret = 0.0
    if retrieve_fn is None:
        try:
            _kr = _lazy_retriever()
            if _kr is not None:
                retrieve_fn = _kr.retrieve
        except Exception:
            retrieve_fn = None
    if retrieve_fn is not None:
        try:
            r = retrieve_fn(text_in)
            if r is not None:
                x_ret = float(r.get("confidence", 0.0))
            else:
                x_ret = 0.0
        except Exception:
            x_ret = 0.0

    # ── ② 生成自一致性 x_con（k=5；异常 → 0.0）────────────────────────
    x_con = 0.0
    seed = _seed_of(text_in)
    sf = sample_fn or generate_fn
    try:
        con, _samples = sample_consistency(sf, text_in, seed)
        x_con = float(con) if con is not None else 0.0
    except Exception:
        x_con = 0.0

    # ── ③ σ 复合 + 三档 + 前缀组装 ─────────────────────────────────────
    sigma = compute_sigma(x_ret, x_con)
    if sigma is None:                      # 资产缺失 → 放行原管线
        final_text = generate_fn(text_in, **kwargs)
        return final_text, {"band": "asset_missing", "sigma": None, "injected": False}

    final_prompt, meta = assemble(text_in, sigma)
    meta.update({"x_ret": x_ret, "x_con": x_con, "sigma": round(sigma, 4), "seed": seed})
    try:
        final_text = generate_fn(final_prompt, **kwargs)
    except Exception:
        # 注入后生成异常 → 回退原 prompt 再试一次（仍失败则上抛）
        final_text = generate_fn(text_in, **kwargs)
        meta["fallback"] = True
    _log(meta)
    return final_text, meta