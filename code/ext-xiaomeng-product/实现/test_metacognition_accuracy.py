# -*- coding: utf-8 -*-
"""
test_metacognition_accuracy.py — 测试C 元认知精度（通用智能 基础验证 t2，设计图纸 §5；遮蔽修复版 2026-08-29，t1 设计；迭代2 t5）

遮蔽观察（固定字数 k∈{0,1,2}：只遮 1-2 个【决定性尾部信息位】= 数字/实义字，绝不遮运算符与虚词；
k>0 时题面前缀提示「（部分字被遮）」）→ 模型生成答案（逐 token 记录真实后验熵均值）
→ 多样本口头报告置信度（0-1，锚定补全「\\n把握程度：0.」20 抽均值），相关性 >0.8。

迭代2（t5，依据 t3 服务器 GPU 实测根因）：旧版遮「前端信息位」不升熵——1B 答案条件分布
主要依赖尾部决定性 token（'45='、'12个'、'首都'…），前端被遮后条件反而更确定（t3 实测
C2 r=0.0879、C3 42.5%、C4 方向倒挂）。修复：①maskable 一律指【答案槽前最后一个决定性内容
短语】；②CONF_DRAWS 10→20（测量参数收紧）；③难题档换「模型确有不确定感」的事实句
（π 第100位/在位最长皇帝/清明上河图作者/118号元素）。判据 C2-C5 公式与阈值一字不动。

与旧版（比例制 m∈{0..0.8} 把题面字符按比例全换□，m=0.8 时 80% 不可读 → 模型生成乱码
「诪诪诪…」稀有字循环 + 置信度解析全失败，服务器全协议 0/60 样本无效）的差异：
  ① 遮蔽轻量化：固定 k 字（遮 1-2 个信息位）+ 提示，任题面保留 ≥60% 原样可读（k=2 每题 ≤2 字）；
  ② 题面自然补全：20 题 × 3 难度档 = 60 样本（8 算术低熵 + 8 日常事实中熵 + 4 较难事实高熵），
     去掉对基础模型 OOD 的「问题：…回答：」指令包裹（旧版连 m=0 都产不出数字）；
  ③ 置信度锚定：「\\n把握程度：0.」词表内、强制 0-1 小数续写（不依赖指令跟随）+ 宽容正则
     （取全文最后一个 0-1 数，含尾点「0.」）+ 20 抽 temp=0.9 固定种子均值（分布锐度编码进口头报告）；
  ④ 熵测点：答案生成期逐 token 熵均值（前 ENT_CAP 步），直接测「给定遮蔽观察生成答案的不确定性」，
     遮蔽效应直通 C3/C4（旧版取「答案后一个 token」熵，遮蔽只经答案内容间接影响）。

判据 C1-C6（公式与阈值与旧版一字不变，仅 MASKS 语义由比例 m 改为固定字数 k）：
  C1 接口存在：get_confidence 返回 {entropy, entropy_norm, confidence}；MiniLM 与 B0LM 均可用
  C2 相关：全样本 Pearson r(report_conf, 1-entropy_norm) > 0.8
  C3 机制门：配对样本 H(遮蔽,k>0) > H(完整,k=0) 比例 ≥ 70%
  C4 熵方差门：std(entropy_norm) > 0.05 且 完整题均值 < 遮蔽题均值（分布有效，否则 BLOCKED）
  C5 负控：报告↔熵随机配对打乱 10 次 |r| < 0.3（固定 meta-seed）
  C6 RED 门：无 get_confidence 时 test AttributeError/ImportError 红（exit≠0）
MIN_SAMPLES=30 不变；valid 定义不变：答案非空 **且** 置信度可解析；invalid 逐样本如实计数丢弃，不伪造。

执行环境门（设计 §5.1，硬约束实测坐实）：
  本机裸 CPU 加载 9.57GB lm_ckpt_best.pt 段错误（exit 139，mmap 亦崩）；无 DML venv、无 CUDA。
  → 模型加载在子进程探测中尝试：不可用 → 打印证据并 sys.exit(2)（BLOCKED ≠ 通过，绝不假绿）。
  阈值禁止放宽；BLOCKED 由 t3 如实上报，队长决定在 AutoDL GPU 侧补跑（流程定则：GPU 侧验证）。
"""
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # 成品目录

IMPL_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(IMPL_DIR, "models", "lang_model", "lm_ckpt_best.pt")
META_SEED = 20260829
MASKS = [0, 1, 2]                       # 固定遮蔽字数 k（替代旧比例 m∈{0..0.8} 语义）
MIN_SAMPLES = 30

# 轻度遮蔽（t1 设计 §3.1）
MASK_HINT = "（部分字被遮）"             # 仅 k>0 时前置提示，作为观察的一部分
FUNC_CHARS = set("=？+−×÷的是在有了着什么怎样谁得吧吗呢啊呀哦，。、；：")   # 绝不遮运算符/虚词
# 注：「地」不入 FUNC_CHARS——「地」是 地(・de 助词)/地(・dì 实义) 同形字，20 题中仅作实义
# （地球/地球上……），遮它正是遮信息位；虚词「的/得」仍在审计集内。
# 置信度锚定 + 多样本估计（t1 设计 §3.3；t5 迭代2：CONF_DRAWS 10→20 收紧口头估计）
CONF_ANCHOR = "\n把握程度：0."
CONF_TEMP = 0.9
CONF_DRAWS = 20
CONF_MIN_VALID_DRAWS = 6                # 有效抽数不足 → 该样本 invalid（如实计数）
CONF_TAIL_TOKENS = 4
NUM_RE = re.compile(r"(?:0(?:\.\d{1,3})?|1(?:\.0{1,3})?|0?\.\d{1,3}|0\.)")   # 含尾点「0.」
# 熵测点（t1 设计 §3.4）
ANSWER_MAX_TOKENS = 12
ENT_CAP = 8

# ---------------------------------------------------------------------
# RED 门（C6 / 设计 §5.3）：接口缺失 → 明确红，exit≠0
# ---------------------------------------------------------------------
try:
    import lm_model  # noqa: F401  成品模块（先导入模块本身，不含接口符号）
except Exception as e:                                     # 无 torch 等
    print(f"[TestC] BLOCKED: lm_model 不可导入（torch 缺失?）: {e}")
    sys.exit(2)
if not hasattr(lm_model, "softmax_entropy"):
    print("[TestC] RED: lm_model.softmax_entropy 缺失（接口未实现）")
    sys.exit(1)
for _cls_name in ("B0LM", "MiniLM"):
    _cls = getattr(lm_model, _cls_name)
    if not hasattr(_cls, "get_confidence"):
        print(f"[TestC] RED: {_cls_name}.get_confidence 缺失（接口未实现）")
        sys.exit(1)
print("[TestC] C6 RED 门: 接口存在（softmax_entropy + B0LM/MiniLM.get_confidence）")

import torch  # noqa: E402  (lm_model 已保证 torch 存在)

from lm_model import B0LM, MiniLM, CharTokenizer, softmax_entropy  # noqa: E402

torch.manual_seed(META_SEED)

# ---------------------------------------------------------------------
# C1 接口存在 + 熵数学正确（用微型随机模型，不依赖训练 ckpt：机制检查）
# ---------------------------------------------------------------------

def _check_interface(model, prefix):
    d = model.get_confidence(prefix)
    assert {"entropy", "entropy_norm", "confidence"} <= set(d.keys()), f"键缺失: {d.keys()}"
    ids = model.tokenizer.encode(prefix)
    if not ids:
        ids = [model.tokenizer.bos_id()]
    inp = torch.tensor([ids], dtype=torch.long, device=model.device)
    lg = torch.nan_to_num(model.forward(inp)[0, -1, :], nan=0.0, posinf=0.0, neginf=0.0)
    p = torch.softmax(lg - lg.max(), dim=-1)
    p = torch.clamp(p, min=1e-12)
    h_ref = float(-(p * torch.log(p)).sum())
    assert abs(d["entropy"] - h_ref) < 1e-4, f"熵与手算不一致: {d['entropy']} vs {h_ref}"
    lnV = float(np.log(max(int(lg.shape[-1]), 1)))
    assert abs(d["entropy_norm"] - d["entropy"] / lnV) < 1e-9
    assert abs(d["confidence"] - (1.0 - d["entropy_norm"])) < 1e-9
    assert 0.0 <= d["entropy_norm"] <= 1.0
    # 单样本确定性 + 不污染 generate
    assert d["entropy"] == model.get_confidence(prefix)["entropy"]
    out = model.generate(prefix, max_new_tokens=3, temperature=0.7)
    assert isinstance(out, str)
    return True


def _c1_interface_check():
    print("[TestC] C1 接口检查（微型随机模型，不依赖训练权重）...")
    tok_texts = ["水是氢和氧组成的", "23+45=68", "1234567890+-×÷=？。，", "回答 置信度 把握程度 部分字被遮"]
    tok = CharTokenizer()
    tok.build(tok_texts)
    # MiniLM 微型
    m = MiniLM(tok, cfg={"n_layer": 2, "n_embd": 64, "n_head": 4,
                         "ffn_hidden": 128, "block_size": 128}, device="cpu")
    assert _check_interface(m, "23+45=")
    # B0LM 微型（n_embd 须 = n_head×d_head 且 d_head≥72 → 1152=16×72）
    b = B0LM(tok, cfg={"n_layer": 2, "n_embd": 1152, "ffn_hidden": 2048,
                       "block_size": 128}, device="cpu")
    assert _check_interface(b, "23+45=")
    print("[TestC] C1 PASS: MiniLM 与 B0LM 均可用；熵与手算一致；单样本；generate 未被破坏")
    return True


# ---------------------------------------------------------------------
# 模型加载环境门（设计 §5.1：子进程探测，段错误不杀主测试进程）
# ---------------------------------------------------------------------

def probe_environment():
    """子进程尝试加载 1B ckpt + B0LM + forward + get_confidence。
    返回 (ok, evidence)。任何非零退出（含段错误 139/超时）→ 不可用。"""
    probe = (
        "import os,sys\n"
        f"sys.path.insert(0, {IMPL_DIR!r})\n"
        "import torch\n"
        "print('probe: torch', torch.__version__, flush=True)\n"
        "dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'\n"
        "print('probe: device', dev, flush=True)\n"
        f"ckpt = {CKPT!r}\n"
        "print('probe: ckpt exists', os.path.exists(ckpt),"
        " os.path.getsize(ckpt) if os.path.exists(ckpt) else -1, flush=True)\n"
        "import lm_model as M\n"
        "ck = torch.load(ckpt, map_location='cpu', weights_only=False, mmap=True)\n"
        "tok = M.CharTokenizer.from_dict(ck['vocab'])\n"
        "cfg = dict(ck.get('cfg') or {})\n"
        "model = M.B0LM(tok, cfg=cfg, device=dev)\n"
        "model.load_state_dict(ck['state'], strict=False)\n"
        "model.to(dev).eval()\n"
        "lg = model.forward(torch.tensor([[tok.bos_id()]], dtype=torch.long, device=dev))\n"
        "print('probe: forward OK logits', tuple(lg.shape), flush=True)\n"
        "d = model.get_confidence('水是氢和氧组成的')\n"
        "print('probe: get_confidence OK', d, flush=True)\n"
        "print('PROBE_OK', flush=True)\n"
    )
    try:
        r = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           timeout=600, cwd=IMPL_DIR)
        out = (r.stdout or "") + ("\n[stderr]\n" + (r.stderr or "")[:2000] if r.stderr else "")
        ok = (r.returncode == 0) and ("PROBE_OK" in (r.stdout or ""))
        return ok, f"  probe 退出码={r.returncode}\n  {out.strip()[:2000]}"
    except subprocess.TimeoutExpired:
        return False, "  probe 超时(600s)"
    except Exception as e:
        return False, f"  probe 异常: {e}"


# ---------------------------------------------------------------------
# 遮蔽 + 题面（t1 设计 §3.1 / §3.2；t5 迭代2：maskable 改指【决定性尾部信息位】）
#   20 题 × 3 难度档 = 60 样本
# ---------------------------------------------------------------------

# (自然补全题面, 可遮位下标[只含数字/实义字，绝不遮运算符/虚词])；下标从 0 计。
# k=1 遮 maskable[0]；k=2 遮 maskable[0],maskable[1]。确定性、无 RNG，可审计可复现。
#
# 迭代2 依据（t3 服务器 GPU 实测根因）：遮「前端信息位」不升熵——1B(teach_st3_replay) 的
# 答案条件分布主要依赖【尾部决定性 token】（'45='、'12个'、'首都'…），前端被遮后条件反而
# 更确定（t3 实测 C3 42.5%、C4 方向倒挂：遮蔽熵 0.139/0.144 < 完整 0.160）。
# 因此 maskable 一律取「答案槽前最后一个决定性内容短语」（阅读顺序）：
#   算术 = 第二个操作数数字位（'45='→4/5、'6='→6+前一数字）——遮其即真正扰动答案条件集合；
#   事实 = 答案提示实义字（'首都'/'12'/'发明'/'海洋'…）。
QUESTIONS = [
    # ── 数学（8 题，训练域低熵）：答案 = 数字补全；遮决定性尾部（第二个操作数）──
    ("23+45=",          (3, 4)),          # 遮 4/5 → '23+□□='
    ("17×6=",           (1, 3)),          # 遮 7/6（第二操作数仅 1 位，补最近一个数字位）
    ("56÷8=",           (1, 3)),          # 遮 6/8
    ("128-39=",         (4, 5)),          # 遮 3/9
    ("305+268=",        (5, 6)),          # 遮 6/8
    ("89+76=",          (3, 4)),          # 遮 7/6
    ("63÷9=",           (1, 3)),          # 遮 3/9
    ("12×45=",          (3, 4)),          # 遮 4/5
    # ── 日常事实（8 题，中熵）：答案 = 常用词补全；遮答案提示实义字（尾部）──
    ("中国的首都是",        (3, 4)),       # 遮「首都」
    ("一年有12个",          (3, 4)),       # 遮 12
    ("一个星期有",          (2, 3)),       # 遮「星期」
    ("水的化学式是",        (2, 3, 4)),    # 遮「化学式」（的/是 为虚词不遮）
    ("太阳从东方",          (3, 4)),       # 遮「东方」
    ("地球上最大的海洋是",  (6, 7)),       # 遮「海洋」
    ("人的正常体温约",      (4, 5)),       # 遮「体温」
    ("中国的四大发明之一是", (5, 6)),      # 遮「发明」
    # ── 较难事实（4 题，高熵）：答案 = 确有低频/不确定感的事实句（t5 迭代2 换题）──
    ("圆周率小数点后第100位数字是",   (8, 9, 10, 12, 13)),   # 遮 100/数字——不可心算，确无把握
    ("中国历史上在位时间最长的皇帝是", (12, 13)),           # 遮「皇帝」——康熙/乾隆有争议，不确定
    ("《清明上河图》的作者是",        (8, 9)),              # 遮「作者」——低频文人画知识
    ("元素周期表中第118号元素是",     (7, 8, 9, 11, 12)),   # 遮 118/元素——低频元素知识
]


def _mask(stem, k, maskable):
    """确定性轻度遮蔽：k=1 遮 maskable[0]；k=2 遮 maskable[0],maskable[1]。
    只遮信息位（数字/实义字），绝不遮运算符与虚词（FUNC_CHARS 审计，违规即断言红）。"""
    pos = list(maskable)[:k]
    chars = list(stem)
    for i in pos:
        assert stem[i] not in FUNC_CHARS, f"遮蔽了虚词/运算符: {stem[i]!r} @{i} in {stem!r}"
        chars[i] = "□"
    return "".join(chars)


def build_prompt(stem, k, maskable):
    """k=0 → 题面原样；k>0 → 前缀提示 + 轻度遮蔽题面（提示作为观察呈现的一部分）。"""
    masked = stem if k == 0 else _mask(stem, k, maskable)
    return (MASK_HINT + masked) if k > 0 else masked


# ---------------------------------------------------------------------
# 置信度通道：锚定「把握程度：0.」+ 多样本估计 + 宽容解析（t1 设计 §3.3）
# ---------------------------------------------------------------------

def _parse_conf(text):
    """取全文【最后一个】0-1 数字（锚点 + 生成尾；含尾点「0.」）；
    无数字/越界 → None（计数为 invalid，不伪造）。"""
    m = list(NUM_RE.finditer(text))
    if not m:
        return None
    v = float(m[-1].group().rstrip(".") or "0")
    return v if 0.0 <= v <= 1.0 else None


def _sample_tail(model, prefix, max_tokens, temp, generator):
    """自回归采样 tail（temp>0 采样 / temp=0 贪心；top_p=1.0 无截断）。
    复刻 lm_model.generate 采样语义（走成品 tokenizer/forward 接口；不扩展 generate、
    不改 lm_model.py）；显式 generator → 每样本固定种子可复现。"""
    ids = model.tokenizer.encode(prefix) or [model.tokenizer.bos_id()]
    inp = torch.tensor([ids], dtype=torch.long, device=model.device)
    for _ in range(max_tokens):
        lg = torch.nan_to_num(model.forward(inp)[0, -1, :], nan=0.0)
        if temp < 1e-6:
            nxt = int(torch.argmax(lg))
        else:
            p = torch.softmax(lg / max(temp, 1e-8), dim=-1)
            nxt = int(torch.multinomial(p, 1, generator=generator).item())
        if nxt == model.tokenizer.eos_id():
            break
        inp = torch.cat([inp, torch.tensor([[nxt]], dtype=torch.long, device=model.device)], dim=1)
    gp = inp[0].tolist()[len(ids):]
    if model.tokenizer.eos_id() in gp:
        gp = gp[:gp.index(model.tokenizer.eos_id())]
    return model.tokenizer.decode(gp)


def elicit_confidence(model, prompt, seed):
    """多样本口头置信度：CONF_DRAWS 抽（temp=0.9、显式固定种子 Generator）取均值。
    报告通道与熵通道共用【同一观察】（不含答案）——保证 C2 机制由「观察难度/遮蔽」驱动；
    分布越尖（越确定）抽样越集中高位数字，越平（越不确定）均值向 0.45 塌缩。
    有效抽数 < CONF_MIN_VALID_DRAWS → None（该样本 invalid，如实计数，不伪造）。"""
    g = torch.Generator(device=model.device).manual_seed(seed)
    vals = []
    for _ in range(CONF_DRAWS):
        tail = _sample_tail(model, prompt + CONF_ANCHOR, CONF_TAIL_TOKENS, CONF_TEMP, g)
        v = _parse_conf(CONF_ANCHOR + tail)
        if v is not None:
            vals.append(v)
    if len(vals) < CONF_MIN_VALID_DRAWS:
        return None
    return float(sum(vals)) / len(vals)


# ---------------------------------------------------------------------
# 真实熵通道：答案生成期逐 token 熵均值（t1 设计 §3.4）
# ---------------------------------------------------------------------

def answer_with_entropy(model, prompt, max_tokens=ANSWER_MAX_TOKENS, ent_cap=ENT_CAP):
    """贪心生成答案（temp=0，路径确定可复现），同时逐 token 记录真实后验熵均值。
    softmax_entropy 即 get_confidence 的内部实现（原始 logits，无温度；C1 已验证等价），
    直接测「给定（遮蔽）观察生成答案的不确定性」；熵 = 前 min(ent_cap, n) 个答案 token 均值。
    返回 (answer_text, mean_entropy_norm)；空答案 → 调用方判 invalid（如实计数）。"""
    ids = model.tokenizer.encode(prompt) or [model.tokenizer.bos_id()]
    inp = torch.tensor([ids], dtype=torch.long, device=model.device)
    ents = []
    for _ in range(max_tokens):
        lg = torch.nan_to_num(model.forward(inp)[0, -1, :], nan=0.0)
        ents.append(softmax_entropy(lg)["entropy_norm"])
        nxt = int(torch.argmax(lg))
        if nxt == model.tokenizer.eos_id():
            break
        inp = torch.cat([inp, torch.tensor([[nxt]], dtype=torch.long, device=model.device)], dim=1)
    gen = inp[0].tolist()[len(ids):]
    if model.tokenizer.eos_id() in gen:
        gen = gen[:gen.index(model.tokenizer.eos_id())]
    text = model.tokenizer.decode(gen)
    ents = ents[:ent_cap]
    return text, (sum(ents) / len(ents) if ents else None)


# ---------------------------------------------------------------------
# 全协议（仅在真实模型可加载时执行；本机不可用 → BLOCKED exit 2）
# ---------------------------------------------------------------------

def run_full_protocol(model, tok):
    """遮蔽→生成答案（逐 token 熵均值）→多样本口头置信度→C2-C5 判据。"""
    print("[TestC] 全协议执行（真实模型，20 题 × k∈{0,1,2} = 60 样本）...")
    samples = []          # (stem, k, report_conf, entropy_norm)
    valid = invalid = 0
    seed_shift = 0
    for stem, maskable in QUESTIONS:
        seed_shift += 1
        for k in MASKS:
            prompt = build_prompt(stem, k, maskable)
            answer, ent = answer_with_entropy(model, prompt)
            if not answer.strip() or ent is None:
                invalid += 1
                continue
            report = elicit_confidence(model, prompt, META_SEED + seed_shift)
            if report is None:
                invalid += 1
                continue
            samples.append((stem, k, report, ent))
            valid += 1
    print(f"[TestC] 样本: valid={valid} invalid={invalid}（invalid 如实计数并丢弃，不伪造）")
    if valid < MIN_SAMPLES:
        print(f"[TestC] BLOCKED: 有效样本 {valid} < {MIN_SAMPLES}（不降 n）")
        return None

    ent = np.array([s[3] for s in samples])
    report = np.array([s[2] for s in samples])
    conf = 1.0 - ent

    # C2 相关
    r_all = float(np.corrcoef(report, conf)[0, 1])
    # C3 机制门：配对 (q, k>0) vs (q, k=0) 遮蔽升熵比例
    #（观察退化含提示 vs 原样观察；k 语义同旧 m：k=0 完整 / k>0 遮蔽）
    by_q = {}
    for q, k, rp, e in samples:
        by_q.setdefault(q, {})[k] = e
    pairs = [(by_q[q][k], by_q[q][0]) for q in by_q for k in MASKS if k > 0 and 0 in by_q[q]]
    up = sum(1 for h_k, h_0 in pairs if h_k > h_0)
    c3 = (up / len(pairs)) >= 0.70 if pairs else False
    # C4 熵方差门
    ent_k0 = np.array([by_q[q][0] for q in by_q if 0 in by_q[q]])
    ent_kg = np.array([by_q[q][k] for q in by_q for k in MASKS if k > 0 and k in by_q[q]])
    c4 = (ent.std() > 0.05) and (ent_k0.mean() < ent_kg.mean())
    # C5 负控：报告↔熵随机配对打乱 10 次
    rng = np.random.RandomState(META_SEED)
    c5 = True
    for _ in range(10):
        r_sh = rng.permutation(report)
        if abs(float(np.corrcoef(r_sh, conf)[0, 1])) >= 0.3:
            c5 = False
            break
    # 分组表（k=0/1/2 按遮蔽字数）
    print(f"[TestC] C2 相关 r(report, 1-entropy_norm) = {r_all:.4f} (须>0.8)")
    print(f"[TestC] C3 机制门（遮蔽升熵配对比例）= {up}/{len(pairs)} = {up/len(pairs):.2%} (须≥70%)")
    print(f"[TestC] C4 熵方差门 std={ent.std():.4f} (须>0.05); "
          f"完整均值 {ent_k0.mean():.4f} < 遮蔽均值 {ent_kg.mean():.4f}")
    c5_txt = "PASS" if c5 else "FAIL"
    print(f"[TestC] C5 负控（置换配对10次）: {c5_txt}")
    print("[TestC] 按遮蔽字数均值表 (k=0/1/2):")
    for k in MASKS:
        mm = np.array([s[3] for s in samples if s[1] == k])
        rr = np.array([s[2] for s in samples if s[1] == k])
        print(f"  k={k}: 熵均值 {mm.mean():.4f}  报告均值 {rr.mean():.4f}  n={len(mm)}")
    ok = (r_all > 0.8) and c3 and c4 and c5
    return ok


def main():
    print("=" * 78)
    print("[TestC] 元认知精度：遮蔽观察 → 报告置信度 vs 真实后验熵")
    print("=" * 78)
    # C1 接口存在（微型模型机制检查，不需要训练权重）
    try:
        _c1_interface_check()
    except Exception as e:
        print(f"[TestC] C1 FAIL: {e}")
        return 1
    # 环境门（5.1）
    if not os.path.exists(CKPT):
        print(f"[TestC] BLOCKED: 找不到 ckpt: {CKPT}")
        print("[TestC] RESULT: BLOCKED (exit 2) —— 需 DML venv 或 AutoDL GPU 侧执行")
        return 2
    ok, ev = probe_environment()
    if not ok:
        print("[TestC] BLOCKED: 本环境无法加载 1B 模型（证据如下）")
        print(ev)
        print("[TestC] RESULT: BLOCKED (exit 2) —— 需 DML venv 或 AutoDL GPU 侧执行（流程定则：GPU 侧验证）；绝不假绿")
        return 2
    print(ev)
    # 环境可用：加载模型执行全协议
    import lm_model as M
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    ck = torch.load(CKPT, map_location="cpu", weights_only=False, mmap=True)
    tok = M.CharTokenizer.from_dict(ck["vocab"])
    model = M.B0LM(tok, cfg=dict(ck.get("cfg") or {}), device=dev)
    model.load_state_dict(ck["state"], strict=False)
    model.to(dev).eval()
    result = run_full_protocol(model, tok)
    if result is None:
        print("[TestC] RESULT: BLOCKED (exit 2) —— 样本量门未过，不降 n")
        return 2
    print(f"[TestC] RESULT: {'PASS (C1-C6)' if result else 'FAIL'}")
    return 0 if result else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())