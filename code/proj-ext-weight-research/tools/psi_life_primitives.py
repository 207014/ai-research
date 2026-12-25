"""Ψ-lang life 权重原语库（2026-12-05 实证补齐）。

把"35B完整能力→life手写权重零训练"的已证机制封装成可复用原语。
别人用这些原语就能手写出会思考/对话/干活的 life 权重（交付物=权重原语系统）。

已证实证（tmp_psi/）：
- 统一组合相干非循环生成 5/5（life_unified_flow）
- 对话/干活/推理 10/10（life_dialogue_work）
- 非线性编码增秩 unlock 9/10@N164（life_nonlinear_ctx）
- 海量 966上下文 11/14 稳定（life_mega_scale，PCA均衡3层）
- clean多语言中英（life_multilingual_clean）
- 整体编译 2896专家关联→life（life_wholesale_compile）

核心机理：
1. 语义在35B output.weight（非token_embd）；life/35B词表ID不对齐须字符串匹配。
2. 均匀均值残差秩亏→线性wq不可分；非线性GDN delta编码增秩→可分离。
3. 正交码+写律 wq=codes@pinv(R) 无干涉精确召回；GDN S=快权重（可训练持久）。
4. PCA确定性均衡多层路由破单头512容量限。
"""
import numpy as np
import torch


def semantic_emb_transfer(lv, out35, tok35, d=512):
    """原语①：语义emb转移。35B output.weight按字符串匹配life token→PCA正交基→life emb。
    lv: life BPEVocab; out35: [V35,2048] output.weight; tok35: {surface:id35}。
    返回 emb[Vlife,d]（单位行，继承35B真语义）, P[d,2048]正交基。"""
    rows = np.zeros((lv.size, out35.shape[1]), dtype=np.float64)
    matched = []
    for i, t in enumerate(lv.tokens):
        j = tok35.get(t)
        if j is not None and j < len(out35):
            rows[i] = out35[j]; matched.append(i)
    X = rows[matched]; Xc = X - X.mean(0)
    cov = Xc.T @ Xc / len(Xc)
    _, Vv = np.linalg.eigh(cov)
    P = Vv[:, -d:].T                      # [d,2048] 正交行
    emb = rows @ P.T
    mu = emb[matched].mean(0)
    mset = set(matched)
    for i in range(lv.size):
        if i not in mset:
            emb[i] = mu * 0.1 + np.random.randn(d) * 0.01
    nrm = np.linalg.norm(emb, axis=1, keepdims=True); nrm[nrm == 0] = 1
    return emb / nrm, P


def setup_gdn(g, d, H, dk, dv, wo_scale=0.0, beta_bias=-10.0, A_log=-10.0):
    """原语②a：GDN基础布线（内容基passthrough，conv直通，beta/gate可控）。"""
    g.wq.weight.data = torch.eye(H * dk, d, dtype=torch.float64)
    g.wk.weight.data = torch.eye(H * dk, d, dtype=torch.float64)
    g.wv.weight.data = torch.eye(H * dv, d, dtype=torch.float64)
    g.wb.weight.data.zero_()
    g.wb.bias = torch.nn.Parameter(torch.full((H,), beta_bias, dtype=torch.float64))
    g.wg.weight.data.zero_()              # gate=sigmoid(0)=0.5常数
    g.wo.weight.data = torch.eye(d, H * dv, dtype=torch.float64) * wo_scale
    g.A_log.data = torch.full((H,), A_log, dtype=torch.float64)
    g.conv.weight.data.zero_(); g.conv.weight.data[:, 0, -1] = 1.0
    g.onorm.weight.data = torch.ones(dv, dtype=torch.float64)


def nonlinear_encoder(model, layers=(0, 1, 2), wo=0.15, A_log=-2.0):
    """原语②b：非线性上下文编码器（增秩unlock）。G层beta>0 delta非线性写序列→残差可分离。
    实证：均匀均值rank115/164→非线性编码rank162→满d512。wo0.15平衡秩vs稳定（0.3→loop）。"""
    cfg = model.cfg; d, H, dk, dv = cfg.d, cfg.heads, cfg.dk, cfg.dv
    for li in layers:
        g = model.blocks[li].mix
        setup_gdn(g, d, H, dk, dv, wo_scale=wo, beta_bias=0.0, A_log=A_log)


def orthogonal_codes(N, dk, H=1):
    """原语③a：正交码（N≤dk时QR正交，无干涉；N>dk随机单位+pinv）。"""
    codes = np.random.randn(N, H, dk)
    for h in range(H):
        if N <= dk:
            Q, _ = np.linalg.qr(codes[:, h, :].T); codes[:, h, :] = Q[:, :N].T
        else:
            codes[:, h, :] /= np.linalg.norm(codes[:, h, :], axis=1, keepdims=True)
    return codes


def orthogonal_recall(model, li, R, V, emb, scale=5.0):
    """原语③b：正交写律召回。键R[N,d]→正交码→wq=codes@pinv(R.T)→S=outer(码,值)。
    GDN S=快权重（可训练持久）。返回S（可保存为交付checkpoint）。值V[N,d]或token id列表。"""
    cfg = model.cfg; d, H, dk, dv = cfg.d, cfg.heads, cfg.dk, cfg.dv
    N = len(R)
    codes = orthogonal_codes(N, dk, H)
    Wq = np.zeros((H * dk, d))
    for h in range(H):
        Wq[h * dk:(h + 1) * dk] = codes[:, h, :].T @ np.linalg.pinv(R.T)
    g = model.blocks[li].mix
    g.wq.weight.data = torch.tensor(Wq, dtype=torch.float64)
    g.wk.weight.data = torch.tensor(Wq, dtype=torch.float64)
    g.wo.weight.data = torch.eye(d, H * dv, dtype=torch.float64)
    S = torch.zeros(1, H, dk, dv, dtype=torch.float64)
    for i in range(N):
        vv = V[i] if isinstance(V, np.ndarray) and V.ndim == 2 else emb[V[i]]
        val = vv[:H * dv].reshape(H, dv)
        for h in range(H):
            S[0, h] += torch.outer(torch.tensor(codes[i, h], dtype=torch.float64),
                                   torch.tensor(val[h], dtype=torch.float64)) * scale
    return S, codes


def pca_router(R, n_groups):
    """原语④：PCA确定性均衡路由。残差投影主成分排序→n_groups等分（保证≤ceil(N/n)<容量+几何有序）。
    破k-means同质坍缩不均。实证：966上下文3层[322,322,322]稳定11/14。"""
    Rn = R / np.linalg.norm(R, axis=1, keepdims=True)
    Rc = Rn - Rn.mean(0)
    _, _, Vt = np.linalg.svd(Rc, full_matrices=False)
    scores = Rn @ Vt[0]; order = np.argsort(scores)
    lab = np.zeros(len(R), dtype=int)
    for i, idx in enumerate(order):
        lab[idx] = i * n_groups // len(R)
    return lab


def inject_recall(model, li, S):
    """把知识S注入G层（beta=0静态召回，S持久快权重）。monkey-patch forward用固定S。"""
    g = model.blocks[li].mix; _o = g.forward; cfg = model.cfg
    def pf(x, st=None, impl="auto"):
        return _o(x, {"S": S.clone(),
                      "conv": torch.zeros(x.shape[0], cfg.conv_k - 1, g.C, dtype=x.dtype)}, impl)
    g.forward = pf


def capture_residual(model, li, sequences, lv):
    """捕获某G层输入残差（精确匹配运行时）。sequences: token id列表的列表。返回R[N,d]。"""
    from life.model.lib import TorchLibrary
    cfg = model.cfg; g = model.blocks[li].mix; _o = g.forward; cap = {}
    def cf(x, st=None, impl="auto"):
        cap['x'] = x.detach().clone(); return _o(x, st, impl)
    g.forward = cf
    R = []
    with torch.no_grad():
        for ids in sequences:
            lib = TorchLibrary(card_dim=cfg.card_dim, dtype=torch.float64)
            ctx = model.new_ctx(1, [lib], identity=[[]])
            model(torch.tensor([ids]), ctx, window=128)
            R.append(cap['x'][0, -1].numpy())
    g.forward = _o
    return np.stack(R)