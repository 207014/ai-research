# -*- coding: utf-8 -*-
"""候选选择器（D2 §5 接口形状；D6 贝叶斯实现）。
机制 = vendor hypothesis_competition 的 Student-t 后验链，等行对应：
  充分统计 → aggregate（逐观测平均对数似然）→ uniform_prior → posterior（归一）。
无温度/权重/可训练参数；n<2 弃权；等权先验保证可逆（vendor 已证明）。
脱耦点（D6）：残差域换成 gate 维 0/1（VERIFIED→0.0，FAILED→1.0）；并列时按 record_id 取首个（uuid 随机，跨轮可不同，并列即无差异）；
  probe 取各候选最新已结算记录（含入统计，偏向自洽者，此处注明）。
覆盖对象：S8 的计数基线（同文件直接覆盖，无 _old）。
"""
import math

from gate import VERIFIED, FAILED

MIN_RESIDUAL_SAMPLES = 2  # 与 vendor 同值（nu=n-1 需 n>=2；D2 弃权口径一致）


class ScorerError(ValueError):
    pass


def _pooled_scale_squared(counts, sums):
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return sum(sums.values()) / float(total)


def _aggregate_log_likelihood(counts, sums, residuals):
    n = max(counts.values()) if counts else 0
    if n < MIN_RESIDUAL_SAMPLES:
        return None
    nu = float(n - 1)
    total = 0.0
    used = 0
    pooled = _pooled_scale_squared(counts, sums)
    for dim in sorted(residuals):
        count = counts.get(dim, 0)
        if count < MIN_RESIDUAL_SAMPLES:
            continue
        residual = float(residuals[dim])
        if not math.isfinite(residual):
            raise ScorerError("residuals must be finite")
        scale_sq = float(sums.get(dim, 0.0)) / float(count)
        if scale_sq == 0.0:
            scale_sq = pooled
        used += 1
        if scale_sq > 0.0:
            ratio = (residual * residual) / (nu * scale_sq)
            if ratio > 0.0:
                total -= (nu / 2.0 + float(count)) * math.log1p(ratio)
        elif residual == 0.0:
            pass
        else:
            total = -math.inf
            break
    if used == 0:
        return None
    return total / float(used)


def _log_sum_exp(terms):
    if not terms:
        raise ScorerError("log_sum_exp requires at least one term")
    numbers = [float(v) for v in terms.values()]
    for number in numbers:
        if math.isnan(number):
            raise ScorerError("log_sum_exp terms must not be NaN")
    top = max(numbers)
    if math.isinf(top):
        return top
    return top + math.log(sum(math.exp(number - top) for number in numbers))


def _posterior(loglikes):
    ids = sorted(loglikes)
    if not ids:
        raise ScorerError("no candidates")
    share = 1.0 / len(ids)
    terms = {}
    for i in ids:
        v = float(loglikes[i])
        if math.isnan(v):
            raise ScorerError("likelihood must not be NaN")
        terms[i] = math.log(share) + v
    finite = [v for v in terms.values() if v != -math.inf]
    if not finite:
        return None
    normalizer = _log_sum_exp(terms)
    if not math.isfinite(normalizer):
        raise ScorerError("posterior normalizer is not finite")
    post = {i: math.exp(terms[i] - normalizer) for i in ids}
    total = sum(post.values())
    if total <= 0.0 or not math.isfinite(total):
        raise ScorerError("posterior has no finite mass")
    return {i: post[i] / total for i in ids}


def _residual_of(record):
    v = 0.0 if record.get("verdict") == VERIFIED else 1.0
    return {"gate%s" % record.get("gate", 1): v}


def _observe(counts, sums, residuals):
    for dim, value in residuals.items():
        number = float(value)
        if not math.isfinite(number):
            raise ScorerError("residuals must be finite")
        counts[dim] = counts.get(dim, 0) + 1
        sums[dim] = sums.get(dim, 0.0) + number * number


def selector(records):
    settled = [r for r in (records or []) if r.get("verdict") in (VERIFIED, FAILED)]
    by_cand = {}
    for r in settled:
        by_cand.setdefault(r.get("candidate_id"), []).append(r)
    eligible = {c: rs for c, rs in by_cand.items() if len(rs) >= MIN_RESIDUAL_SAMPLES}
    if not eligible:
        return {"chosen": None, "posterior": None, "abstain": True}
    loglikes = {}
    first_verified = {}
    for c in sorted(eligible, key=str):
        rs = eligible[c]
        counts, sums = {}, {}
        for r in rs:
            _observe(counts, sums, _residual_of(r))
        probe = _residual_of(max(enumerate(rs), key=lambda t: (t[1].get("created_at", 0), t[0]))[1])
        loglikes[c] = _aggregate_log_likelihood(counts, sums, probe)
        if loglikes[c] is None:
            loglikes[c] = -math.inf
        ver = [r for r in sorted(rs, key=lambda x: (x.get("created_at", 0), x.get("record_id", "")))
               if r.get("verdict") == VERIFIED]
        first_verified[c] = ver[0] if ver else None
    posterior = _posterior(loglikes)
    if posterior is None:
        return {"chosen": None, "posterior": None, "abstain": True}
    winner = max(sorted(posterior, key=str), key=lambda c: posterior[c])
    win_rec = first_verified[winner]
    if win_rec is None:
        return {"chosen": None, "posterior": posterior, "abstain": True}
    return {"chosen": win_rec.get("record_id"), "posterior": posterior, "abstain": False}
