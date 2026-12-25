"""训练脚手架：目标可见的词面老师（RPT 式）。上岗不用，不在模型里，也不在库里。

每个查询：看“紧接着的下一句”的词面，在可检索的库里按词面余弦选条目（教师强制）。两个用法：
  p_ss  比例的查询直接用老师选的条目（scheduled sampling，随训练退火到 0）；
  lam_ret 对检索分布加 KL，把钥匙往老师的分布拉。老师分布取 sharp（ret_temp 小，接近 one-hot）：
  软老师的梯度对非正例排斥太弱，卡片会塌缩成同一个方向。
只在“最像的那条词面相似度 > ret_gate”时才用：随机的下一句没有可学的对应。

词面向量由老师自己从 lib.tokens 现算并缓存（按库对象弱引用，库被回收即释放），库本身不存任何词面东西。
"""
import bisect
import math
import weakref
import numpy as np
import torch

from life.model.vocab import N_SPECIAL


def lexvec(tokens, dim):
    v = np.zeros(dim, dtype=np.float32)
    for t in tokens:
        if t >= N_SPECIAL:
            v[((t * 2654435761) & 0xFFFFFFFF) % dim] += 1.0
    v = np.sqrt(v)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class LexicalTeacher:
    def __init__(self, lex_dim=512, ret_temp=0.2, ret_gate=0.5):
        self.lex_dim, self.ret_temp, self.ret_gate = lex_dim, ret_temp, ret_gate
        self._lex = weakref.WeakKeyDictionary()        # lib → (已算到的条数, 词面矩阵)

    def _index(self, lib):
        arr, n = self._lex.get(lib, (np.zeros((0, self.lex_dim), np.float32), 0))
        if lib.n > n:
            arr = np.concatenate([arr, np.stack([lexvec(lib.tokens[j], self.lex_dim) for j in range(n, lib.n)])])
            self._lex[lib] = (arr, lib.n)
        return arr[: lib.n]

    def __call__(self, model, lib, q, qs, ids_row, cut, qpos, ch, cs, seen, opt):
        """作为 opt["teacher"] 传给 LifeModel.forward。返回 (选中的条目, 它们的分数, 检索损失或 None)。"""
        p_ss, lam = opt.get("p_ss", 0.0), opt.get("lam_ret", 0.0)
        if p_ss == 0 and lam == 0:
            return ch, cs, None
        n_q = len(qs)
        ends = sorted(x for x in range(len(ids_row)) if ids_row[x] in model.end_ids)
        tv = np.zeros((n_q, self.lex_dim), dtype=np.float32)
        for r, e in enumerate(qs):
            j = bisect.bisect_right(ends, e[0])
            stop = ends[j] + 1 if j < len(ends) else len(ids_row)
            tv[r] = lexvec(ids_row[e[0] + 1: stop], self.lex_dim)
        tsc = torch.from_numpy(tv @ self._index(lib).T).masked_fill(~lib._eligible(cut), float("-inf"))
        # 老师也只从真实经历里挑：ptr>=0 的派生条目（段/原型/想）不进教师强制
        em, sm, lm, pm = lib.meta(torch.arange(tsc.shape[1]).expand(n_q, -1))
        tsc = tsc.masked_fill(pm >= 0, float("-inf"))
        if seen is not None:             # 前几轮已借的，这一轮不再选（-1 永远对不上，不会误伤第 0 条）
            tsc = tsc.masked_fill((torch.arange(tsc.shape[1])[None, None, :] == seen[:, :, None]).any(1), float("-inf"))
        has = torch.isfinite(tsc).any(1) & (tsc.max(1).values > self.ret_gate)
        loss = None
        if lam > 0 and has.any():
            full = lib.scores_all(q, cut) / math.sqrt(model.cfg.card_dim)
            _, _, _, pf = lib.meta(torch.arange(full.shape[1]).expand(n_q, -1))
            full = full.masked_fill(pf >= 0, float("-inf"))          # 同上：派生条目不进检索分布
            if seen is not None:
                full = full.masked_fill((torch.arange(full.shape[1])[None, None, :] == seen[:, :, None]).any(1), float("-inf"))
            ok = has & (torch.isfinite(full).sum(1) >= 2)
            if ok.any():
                fin = torch.isfinite(full[ok])
                tdist = torch.softmax(tsc[ok] / self.ret_temp, 1).masked_fill(~fin, 0.0)
                logm = torch.log_softmax(full[ok], 1).masked_fill(~fin, 0.0)
                loss = lam * (tdist * (torch.log(tdist.clamp(min=1e-9)) - logm)).sum(1).mean()
        if p_ss > 0 and has.any():
            use = has & (torch.rand(n_q) < p_ss)
            if use.any():
                kk = min(model.cfg.k_ret, tsc.shape[1])
                tv_, ti_ = tsc.topk(kk, dim=1)
                tids = ti_.masked_fill(~torch.isfinite(tv_), -1)
                if kk < model.cfg.k_ret:
                    tids = torch.cat([tids, torch.full((n_q, model.cfg.k_ret - kk), -1, dtype=torch.long)], 1)
                d = (q[:, None, :] * lib.cards(tids).to(q.dtype)).sum(-1) / math.sqrt(model.cfg.card_dim)
                e_, s_, l_, _ = lib.meta(tids)
                tsco = (d + model.score_bias(qpos[:, None] - e_, s_, l_).to(d.dtype)).masked_fill(tids < 0, float("-inf"))
                ch = torch.where(use[:, None], tids, ch)
                cs = torch.where(use[:, None], tsco, cs)
        return ch, cs, loss
