import math
import random
import pytest
import torch
from life.model import vocab as V
from life.model.config import Config
from life.model.gdn import GDN
from life.model.lib import TorchLibrary
from life.model.memory import PKMemory
from life.model.model import FFN, LifeModel, _quant, _quant_rows, UnitState


def make(seed=0, **kw):
    torch.manual_seed(seed)
    voc = V.Vocab.build("abcdefghijklmnopqrstuvwx。！？", 400)
    base = dict(vocab_size=voc.size, d=32, heads=2, dk=16, dv=16, ffn=64, chunk=8, window_max=16, window_train=(8, 16),
                card_dim=32, k_ret=2, ret_rounds=2, cand_m=8, unit_cap=12, min_gap=3, fan=3, hl_base=2.0,
                pkm_layers=(2, 5), pkm_sub=8, pkm_heads=2, pkm_k=4, pkm_dq=8)
    base.update(kw)
    cfg = Config(**base)
    m = LifeModel(cfg, voc.end_ids).eval()
    for name in ("wq_res", "age_b", "sal_b", "lvl_b", "pq"):         # 零初始化会让这些路径不起作用，测试必须让它们起作用
        torch.nn.init.normal_(getattr(m, name).weight, std=0.5)
    for blk in m.blocks:
        if blk.kind == "A":
            torch.nn.init.normal_(blk.cross.wo.weight, std=0.3)
            torch.nn.init.normal_(blk.cross.id_gate, std=1.0)
    return m.double(), voc, cfg


IDENT = [[V.FIRST_CHAR + 3, V.FIRST_CHAR + 4, V.FIRST_CHAR + 5], [V.FIRST_CHAR + 9]]


def stream(voc, T, seed=0, with_self=True, with_types=False):
    """玩具流：像真实流一样每句以类型 token 开头。with_types：偶尔换外界类型（<体>/<果>/<空>），这样来源切换 = 事件边界（17 号）才会发生；
    只有 <外>+<自><说> 的话全程是一个事件（自己说的属于当前事件）。"""
    rnd = random.Random(seed)
    letters = [voc.c2i[c] for c in "abcdefghijklmnopqrstuvwx"]
    ends = [voc.c2i[c] for c in "。！？"]
    types = [V.SPECIAL_ID[k] for k in ("<外>", "<体>", "<果>", "<空>")]
    W = V.SPECIAL_ID["<外>"]
    out = [W]
    while len(out) < T:
        n = rnd.randint(2, 7)
        out += [rnd.choice(letters) for _ in range(n)] + [rnd.choice(ends)]
        if with_self and rnd.random() < 0.15:
            out += [V.SELF, V.SPECIAL_ID["<说>"]] + [rnd.choice(letters) for _ in range(3)] + [V.STOP]
        out += [rnd.choice(types) if with_types and rnd.random() < 0.3 else W]
    return torch.tensor(out[:T])


def new_lib(cfg):
    return TorchLibrary(cfg.card_dim, torch.float64)


def run(m, cfg, ids, chunks, window=16):
    lib = new_lib(cfg)
    ctx = m.new_ctx(1, [lib], identity=[IDENT])
    outs, a = [], 0
    with torch.no_grad():
        for c in chunks:
            outs.append(m(ids[None, a:a + c], ctx, window=window)["logits"])
            a += c
    return torch.cat(outs, 1), lib, ctx


def test_forward_and_params():
    m, voc, cfg = make()
    ids = stream(voc, 60)
    lg, lib, ctx = run(m, cfg, ids, [60])
    assert lg.shape == (1, 60, cfg.vocab_size) and torch.isfinite(lg).all()
    assert lib.n > 5 and ctx.pos == 60
    # 值表只算一次：两个记忆层引用同一张
    mems = [b.ffn for b in m.blocks if isinstance(b.ffn, PKMemory)]
    assert len(mems) == 2 and mems[0].values[0] is mems[1].values[0] is m.mem_values
    assert sum(p.numel() for p in m.parameters()) == m.param_count()
    assert len({id(p) for p in m.parameters()}) == len(list(m.parameters()))


def test_stepwise_equals_window():
    """整段一次算，和任意切分逐段接力算（含两轮检索、事件边界收组、半句接力、借书接力、快权重），logits 必须一致。
    事件边界跨窗口也必须一致：逐步 1 个 token 一个窗口时，边界检测靠 UnitState 接力。"""
    m, voc, cfg = make()
    ids = stream(voc, 150, seed=3, with_types=True)
    full, lib1, ctx1 = run(m, cfg, ids, [150])
    for chunks in ([1] * 150, [7] * 21 + [3], [30, 1, 50, 1, 68]):
        part, lib2, _ = run(m, cfg, ids, chunks)
        assert (full - part).abs().max() < 1e-8, chunks
        assert lib1.n == lib2.n and lib1.end_pos == lib2.end_pos and lib1.level == lib2.level
        for j in range(lib1.n):
            assert (lib1.content[j] - lib2.content[j]).abs().max() < 1e-8
    # 借书真的发生过、并且真的影响了输出（否则这个测试什么也没测）
    assert ctx1.carry[0] is not None and any(t is not None for t in ctx1.carry[0]["items"])
    assert max(lib1.level) >= 1
    saved = [b.cross.wo.weight.clone() for b in m.blocks if b.kind == "A"]
    for b in m.blocks:
        if b.kind == "A":
            torch.nn.init.zeros_(b.cross.wo.weight)
    off, _, _ = run(m, cfg, ids, [150])
    assert (full - off).abs().max() > 1e-3
    for b, w in zip([b for b in m.blocks if b.kind == "A"], saved):
        b.cross.wo.weight.data.copy_(w)


def test_causality():
    """改动未来 token，过去位置的 logits 不变。"""
    m, voc, cfg = make()
    ids = stream(voc, 120, seed=5)
    base, _, _ = run(m, cfg, ids, [120])
    for cut in (30, 61, 100):
        ids2 = ids.clone()
        ids2[cut:] = torch.randint(V.FIRST_CHAR, cfg.vocab_size, (120 - cut,))
        out, _, _ = run(m, cfg, ids2, [120])
        assert (base[:, :cut] - out[:, :cut]).abs().max() < 1e-8, cut


def test_retrieval_is_outside_window():
    m, voc, cfg = make()
    ids = stream(voc, 200, seed=7)
    lib = new_lib(cfg)
    ctx = m.new_ctx(1, [lib])
    with torch.no_grad():
        o = m(ids[None], ctx, window=16)
    sel = o["aux"]["sel"][0]
    assert sel
    got = 0
    for (i, chosen) in sel:
        valid = [j for j in chosen if j >= 0]
        assert len(valid) == len(set(valid))                       # 两轮之间没有重复
        for j in valid:
            got += 1
            assert lib.end_pos[j] <= i - 16, (i, j, lib.end_pos[j])   # 只借窗口之外的（上层条目的 end_pos 是它最后一个子条目的）
    assert got > 10


def test_reset_working_makes_recent_retrievable():
    """睡醒后工作窗清空，睡前的句子（本来在窗口里）要变成可检索的；快权重 S 不被清。"""
    m, voc, cfg = make()
    ids = stream(voc, 80, seed=9)
    lib = new_lib(cfg)
    ctx = m.new_ctx(1, [lib])
    with torch.no_grad():
        m(ids[None, :40], ctx, window=16)
        S = {l: st["S"].clone() for l, st in ctx.gdn.items()}
        ctx.reset_working()
        assert all((ctx.gdn[l]["S"] == S[l]).all() for l in S)
        o = m(ids[None, 40:80], ctx, window=16)
    recent = [j for (i, ch) in o["aux"]["sel"][0] for j in ch if j >= 0 and 24 <= lib.end_pos[j] < 40]
    assert recent, "睡前最近的句子应当可以被借到"


def test_grads_reach_everything_from_lm_loss_alone():
    """只用语言损失：钥匙、卡、第 2 轮修正、读记忆、稀疏记忆的半键/查询/值表、下层，梯度都不为零。
    钥匙和卡靠的是检索权重 w 加权融合各条目的注意力输出（GCA 式）。"""
    m, voc, cfg = make()
    m.train()
    ids = stream(voc, 120, seed=11)
    ctx = m.new_ctx(1, [new_lib(cfg)], identity=[IDENT])
    out = m(ids[None, :-1], ctx, targets=ids[None, 1:], window=8)
    out["loss"].backward()
    P = dict(m.named_parameters())
    for name in ("wq_ret.weight", "wc_ret.weight", "wq_res.weight", "mem_kv.wK.weight", "mem_kv.wV.weight", "mem_kv.pk.weight",
                 "blocks.3.cross.wq.weight", "blocks.3.cross.wo.weight", "blocks.3.cross.id_gate",
                 "mem_values.weight", "blocks.2.ffn.k1", "blocks.2.ffn.k2", "blocks.2.ffn.wq.weight", "blocks.2.ffn.w1.weight",
                 "blocks.5.ffn.w2.weight", "blocks.0.mix.wq.weight", "pq.weight", "age_b.weight", "lvl_b.weight"):
        assert P[name].grad is not None and P[name].grad.abs().sum() > 0, name


def test_batch_streams_independent():
    m, voc, cfg = make()
    a, b = stream(voc, 90, seed=1), stream(voc, 90, seed=2)
    ctx = m.new_ctx(2, [new_lib(cfg), new_lib(cfg)], identity=[IDENT, IDENT])
    with torch.no_grad():
        out = m(torch.stack([a, b]), ctx, window=16)["logits"]
    solo, _, _ = run(m, cfg, a, [90])
    assert (out[0] - solo[0]).abs().max() < 1e-8


def test_stored_content_is_the_h2_itself():
    """零传输的可执行定义：库里存的内容 = 第 2 层激活按行量化，一个字节都没经过别的计算；
    A 层的记忆读头吃的就是库里取回的那份。"""
    m, voc, cfg = make()
    ids = stream(voc, 100, seed=13)
    cap, mem_in = {}, []

    def grab_h2(mod, i, o):                      # hook 不能有返回值：返回值会替换这一层的输出
        cap.setdefault("h2", o[0].detach())

    def grab_mem(mod, i, o):
        mem_in.append(i[0].detach())
    m.blocks[1].register_forward_hook(grab_h2)
    m.mem_kv.register_forward_hook(grab_mem)
    lib = new_lib(cfg)
    ctx = m.new_ctx(1, [lib], identity=[IDENT])
    with torch.no_grad():
        out = m(ids[None], ctx, window=16)
    h2 = cap["h2"][0]
    n0 = 0
    for j in range(lib.n):
        if lib.level[j] == 0:
            n, e = len(lib.tokens[j]), lib.end_pos[j]
            assert torch.equal(lib.content[j], _quant_rows(h2[e - n + 1: e + 1])), j
            n0 += 1
    assert n0 > 5
    items = [t for (_, _, _, p, cont) in out["aux"]["buf"][0] for t in cont if t is not None]
    assert items and len(mem_in) == 1
    batch = mem_in[0]
    for t in items[:20]:
        assert any(torch.equal(batch[r, : t.shape[0]], t) for r in range(batch.shape[0]))


def test_rows_quant_is_exact_and_idempotent():
    x = torch.randn(7, 12, dtype=torch.float64) * torch.logspace(-3, 3, 7, dtype=torch.float64)[:, None]
    q = _quant_rows(x)
    assert torch.equal(_quant_rows(q), q)                        # 量化过的再量化，逐位不变（Rust 里存的整数取回来才与这里一致）
    assert ((q - x).abs().amax(-1) <= x.abs().amax(-1) / 127).all()


def test_pkm_topk_exact():
    """乘积键取到的格子 = 在 n² 个完整键上暴力求 top-k。"""
    torch.manual_seed(3)
    cfg = Config(d=16, pkm_sub=16, pkm_heads=2, pkm_k=4, pkm_dq=8)
    values = torch.nn.Embedding(256, 16)
    mem = PKMemory(cfg, values).double().eval()      # eval：无探索加成，lookup 应精确等于暴力 top-k
    x = torch.randn(10, 16, dtype=torch.float64)
    idx, w, _ = mem.lookup(x)
    q = mem.qn(mem.wq(x).view(10, 2, 2, 4))
    k1, k2 = mem._kn(mem.k1), mem._kn(mem.k2)
    for h in range(2):
        full = (q[:, h, 0] @ k1[h].T)[:, :, None] + (q[:, h, 1] @ k2[h].T)[:, None, :]          # [10,16,16]
        want = (full * 8 ** -0.5).flatten(1).topk(4, -1).indices
        assert (idx[:, h].sort(-1).values == want.sort(-1).values).all()
    assert torch.allclose(w.sum(-1), torch.ones(10, 2, dtype=torch.float64))


def test_pkm_not_in_lower_layers():
    with pytest.raises(AssertionError):
        make(pkm_layers=(1,))


def test_rollup_levels():
    """段 = 事件（17 号）：同一来源类型连续的句子收成一段，来源一切换就分段；事 = 每 fan 段收一条。
    上层卡 = 子卡之和归一化再量化；上层内容 = 各子内容的平均并排；end_pos 不减。公式与按数量收时完全相同。"""
    m, voc, cfg = make(fan=3)
    ids = stream(voc, 400, seed=17, with_self=True, with_types=True)
    _, lib, _ = run(m, cfg, ids, [400])
    n = [lib.level.count(l) for l in range(3)]
    assert n[1] >= 3 and n[2] == n[1] // 3 and n[1] <= n[0]                 # 段数 ≤ 句数（一段 ≥ 1 句）；事每 3 段一条（不满不收）
    assert all(lib.end_pos[i] <= lib.end_pos[i + 1] for i in range(lib.n - 1))
    for j1 in (j for j in range(lib.n) if lib.level[j] == 1):             # 每一段：子条目全是同一来源类型、同层连续
        kids = [lib.ptr[j1]]
        while len(kids) < n[0] and lib.nxt[kids[-1]] >= 0 and lib.level[lib.nxt[kids[-1]]] == 0 and lib.end_pos[lib.nxt[kids[-1]]] <= lib.end_pos[j1]:
            kids.append(lib.nxt[kids[-1]])
        assert len(kids) >= 1 and all(lib.level[k] == 0 for k in kids)
        assert lib.end_pos[j1] == lib.end_pos[kids[-1]]                      # 段 end_pos = 末句 end_pos
        assert all(lib.source[k] in m.world_srcs | {V.SRC_SAID, V.SRC_THOUGHT} for k in kids)   # 段 = 一个事件：外界句 + 自己说的/想的
        if len(kids) <= cfg.unit_cap:                                       # 子条目不超 cap 时公式逐位相同（超了会分组平均，另测）
            want = _quant(torch.nn.functional.normalize(lib.cards(torch.tensor(kids)).sum(0), dim=-1) * math.sqrt(cfg.card_dim), cfg.card_q)
            assert torch.equal(lib._all_cards()[j1], want)
            assert torch.equal(lib.content[j1], _quant_rows(torch.stack([lib.content[k].mean(0) for k in kids])))


def test_long_event_collapses_to_unit_cap_rows():
    """长事件（一篇文章几百句、没有类型切换）收成的段：内容行数 ≤ unit_cap（MemKV 的句内位置嵌入只有 2·unit_cap+2 行，
    17 号实测在真实长文上越界炸过）。按顺序分组平均：顺序保留、分辨率降。"""
    m, voc, cfg = make(unit_cap=8, fan=4)
    W, STOP = V.SPECIAL_ID["<外>"], V.STOP
    c = [voc.c2i["a"]] * 3
    ids = torch.tensor(([W] + c + [STOP]) * 30)                     # 30 句、一个事件（全程 <外>）
    _, lib, ctx = run(m, cfg, ids, [len(ids)])
    m.close_levels(ctx, 0)
    segs = [j for j in range(lib.n) if lib.level[j] == 1]
    assert segs and all(lib.content[j].shape[0] <= 8 for j in segs)
    assert lib.content[segs[0]].shape[0] == 8                           # 30 句 → 正好折到 8 行（4,4,4,4,4,4,3,3）
    # 借回时 MemKV 不越界（新 ctx 接着库末尾的位置，像 Life.__init__ 那样）
    ctx2 = m.new_ctx(1, [lib], identity=[IDENT])
    ctx2.pos = ctx2.reset_pos = lib.end_pos[-1] + 1
    with torch.no_grad():
        m(torch.tensor([([W] + c + [STOP]) * 3]), ctx2, window=4)


def test_positional_fetch_within_event():
    """位置条目（17 号 §2）：只借本事件（ev_first 起）、只借窗外、不是“想”、最多 cap 条最近优先；相似检索已借到的不重复。
    cap=0 时逐位等于没有这个机制（安全阀）。pos_w 有梯度（模型能学会用它）。"""
    m, voc, cfg = make(ev_fetch_cap=3)
    W, S, SAY, STOP, B = (V.SPECIAL_ID[k] for k in ("<外>", "<自>", "<说>", "<止>", "<体>"))
    c = [voc.c2i["a"]] * 4
    ev1 = [W] + c + [STOP, S, SAY] + c + [STOP]                                    # 事件 1：外 + 说
    ev2 = ([W] + c + [STOP]) * 7 + [S, SAY] + c + [STOP]                          # 事件 2：7 句外 + 说（够长，前面的出窗）
    ids = torch.tensor(ev1 + ev2)
    lib = new_lib(cfg)
    ctx = m.new_ctx(1, [lib])
    seen = {}
    orig = m._positional
    def spy(lib_, ev_first, cut, exclude):
        out = orig(lib_, ev_first, cut, exclude)
        seen.setdefault("calls", []).append((ev_first, cut, list(out)))
        return out
    m._positional = spy
    with torch.no_grad():
        m(ids[None], ctx, window=8)                                                # 窗 8：事件 2 的前几句会出窗
    assert seen["calls"], "应当发生过位置取材"
    for ev_first, cut, out in seen["calls"]:
        assert all(j >= ev_first for j in out)                                     # 只借本事件
        assert all(lib.end_pos[j] <= cut for j in out)                             # 只借窗外
        assert all(lib.level[j] == 0 and lib.source[j] != V.SRC_THOUGHT for j in out)
        assert len(out) <= 3 and out == sorted(out, reverse=True)                  # ≤cap，最近优先
    # 有一次真的借到了（事件 2 够长）
    assert any(len(out) > 0 for _, _, out in seen["calls"])
    # cap=0：不发生位置取材，且输出与 cap=3 但 pos_w=0 时不同路径等价——这里只验“关了就不取”
    m0, _, cfg0 = make(ev_fetch_cap=0)
    calls0 = []
    m0._positional = lambda *a: calls0.append(1) or []
    lib0 = new_lib(cfg0)
    with torch.no_grad():
        m0(ids[None], m0.new_ctx(1, [lib0]), window=8)
    assert not calls0


def test_positional_weight_learns():
    """pos_w 从 0 起步；只用语言损失反传，它的梯度不为零（位置条目这条路能被学到）。"""
    m, voc, cfg = make(ev_fetch_cap=3)
    W, S, SAY, STOP = (V.SPECIAL_ID[k] for k in ("<外>", "<自>", "<说>", "<止>"))
    c = [voc.c2i["a"]] * 4
    ids = torch.tensor((([W] + c + [STOP, S, SAY] + c + [STOP]) * 6))
    ctx = m.new_ctx(1, [new_lib(cfg)])
    out = m(ids[None, :-1], ctx, targets=ids[None, 1:], window=8)
    out["loss"].backward()
    assert m.pos_w.grad is not None and m.pos_w.grad.abs() > 0


def test_long_event_cost_is_flat():
    """事件 10 倍长，位置条目数不随事件长涨（≤cap）：O(cap) 不是 O(n)。"""
    m, voc, cfg = make(ev_fetch_cap=4)
    W, S, SAY, STOP = (V.SPECIAL_ID[k] for k in ("<外>", "<自>", "<说>", "<止>"))
    c = [voc.c2i["a"]] * 4
    unit = [W] + c + [STOP, S, SAY] + c + [STOP]
    for n in (5, 50):
        lib = new_lib(cfg)
        ctx = m.new_ctx(1, [lib])
        sizes, orig = [], m._positional
        m._positional = lambda *a: (lambda o: (sizes.append(len(o)), o)[1])(orig(*a))
        with torch.no_grad():
            m(torch.tensor([unit * n]), ctx, window=8)
        m._positional = orig
        assert sizes and max(sizes) <= 4 and (n == 5 or max(sizes) == 4)         # 长事件一定取满 cap；短事件 ≤ cap


def test_event_boundary_on_source_switch():
    """事件边界的精确语义：<外>→<自><说> 不切（自己说的属于当前事件）；下一个 <外>/<体>/<空> 才切；
    最后一个事件要等下一个切换（或睡前 close_levels）才收。ev_first 指向事件第一句。"""
    m, voc, cfg = make()
    W, S, SAY, STOP, B, E = (V.SPECIAL_ID[k] for k in ("<外>", "<自>", "<说>", "<止>", "<体>", "<空>"))
    c = [voc.c2i["a"]] * 3
    ids = torch.tensor([W] + c + [STOP, S, SAY] + c + [STOP, W] + c + [STOP]        # 事件 1：外 + 自己说 + 外（3 句入库）
                       + [B] + c + [STOP]                                            # 事件 2：体感（1 句，不收段）
                       + [E, W] + c + [STOP, S, SAY] + c + [STOP]                    # 事件 3：空后新外 + 说（最后一个事件，未收）
                       + [W] + c + [STOP])                                            # （连续切换 <空>→<外>：中间无入库句，无副作用）
    _, lib, ctx = run(m, cfg, ids, [len(ids)])
    lv = lib.level
    assert lv.count(1) == 1, lv                                               # 只有事件 1 收成段
    s1 = lv.index(1)
    kids = [lib.ptr[s1]]
    while lib.nxt[kids[-1]] >= 0 and lib.level[lib.nxt[kids[-1]]] == 0 and lib.end_pos[lib.nxt[kids[-1]]] <= lib.end_pos[s1]:
        kids.append(lib.nxt[kids[-1]])
    assert len(kids) == 3 and {lib.source[k] for k in kids} == {V.SRC_WORLD, V.SRC_SAID}
    u = ctx.units[0]
    # 库：句 0,1,2 → 段 3（事件 1 收）；句 4 = 体感事件；句 5,6,7 = 事件 3（外 + 说 + 外，最后一个事件未收）
    assert lib.n == 8 and lv == [0, 0, 0, 1, 0, 0, 0, 0]
    assert u.ev_first == 5 and u.ev_first_next is False and u.ev_carry is False
    m.close_levels(ctx, 0)
    assert lv.count(1) == 2                                                   # 睡前把事件 3 也收掉


def test_close_levels_before_sleep():
    """睡前把没满的事件也收掉：段收成事，所有层清空。"""
    m, voc, cfg = make(fan=4)
    ids = stream(voc, 120, seed=19, with_self=True, with_types=True)
    _, lib, ctx = run(m, cfg, ids, [120])
    before = lib.n
    m.close_levels(ctx, 0)
    assert lib.n > before and all(len(v) == 0 for v in ctx.lvl[0].values())


def test_half_sentence_carry():
    """一句话横跨两个窗口：入库的内容与整段一次算出来的一致。"""
    m, voc, cfg = make()
    ids = stream(voc, 100, seed=21)
    _, lib1, _ = run(m, cfg, ids, [100])
    _, lib2, _ = run(m, cfg, ids, [5] * 20)
    assert lib1.n == lib2.n
    for j in range(lib1.n):
        assert (lib1.content[j] - lib2.content[j]).abs().max() < 1e-8 and lib1.tokens[j] == lib2.tokens[j]


def test_upper_derived_excluded_thought_context_allowed():
    m, voc, cfg = make()
    lib = new_lib(cfg)
    card = torch.ones(cfg.card_dim, dtype=torch.float64)
    lib.append([V.FIRST_CHAR], card, torch.ones(1, cfg.d, dtype=torch.float64), 1, V.SRC_WORLD, 0, -1, 0)
    lib.append([], card, torch.ones(1, cfg.d, dtype=torch.float64), 2, V.SRC_THOUGHT, 0, 0, 0)
    lib.append([], card, torch.ones(1, cfg.d, dtype=torch.float64), 3, V.SRC_WORLD, 0, 0, 1)
    q = torch.ones(1, cfg.card_dim, dtype=torch.float64)
    ids, sc, _ = m._find(lib, q, [None], torch.tensor([20]), torch.tensor([10]), False, None, [], {})
    assert not torch.isnan(sc).any()
    flat = ids.flatten().tolist()
    assert 1 in flat and 2 not in flat
    assert (sc[ids < 0] == float("-inf")).all()


def test_round2_starts_as_next_best():
    """第 2 轮的修正为零时，两轮借到的正好是打分排第 1..k 和第 k+1..2k 的条目，没有重复。"""
    m, voc, cfg = make()
    torch.nn.init.zeros_(m.wq_res.weight)
    lib = new_lib(cfg)
    g = torch.Generator().manual_seed(1)
    for i in range(40):
        card = _quant(torch.nn.functional.normalize(torch.randn(cfg.card_dim, generator=g, dtype=torch.float64), dim=-1) * math.sqrt(cfg.card_dim), cfg.card_q)
        lib.append([V.FIRST_CHAR], card, torch.zeros(1, cfg.d, dtype=torch.float64), 5 * i, 0, 0, -1)
    q = _quant(torch.nn.functional.normalize(torch.randn(3, cfg.card_dim, generator=g, dtype=torch.float64), dim=-1) * math.sqrt(cfg.card_dim), cfg.card_q)
    cut = torch.tensor([120, 150, 190])
    qpos = cut + 16
    ids, sc, _ = m._find(lib, q, [None] * 3, qpos, cut, False, None, [], {})
    for r in range(3):
        n = lib.prefix_len(int(cut[r]))
        e, s, lv, _ = lib.meta(torch.arange(n)[None])
        score = (lib.scores_all(q[r:r + 1], cut[r:r + 1])[0, :n] / math.sqrt(cfg.card_dim)
                 + m.score_bias(qpos[r] - e[0], s[0], lv[0]).double())
        # 候选先按点积取前 cand_m 个，再加偏置重排：在这个候选池里取 top-2k
        cand = lib.scores_all(q[r:r + 1], cut[r:r + 1])[0, :n].sort(descending=True, stable=True).indices[: cfg.cand_m + cfg.k_ret]
        pool = cand[: cfg.cand_m]
        r1 = pool[score[pool].sort(descending=True, stable=True).indices[: cfg.k_ret]]
        rest = torch.tensor([c for c in cand.tolist() if c not in r1.tolist()][: cfg.cand_m])
        r2 = rest[score[rest].sort(descending=True, stable=True).indices[: cfg.k_ret]]
        assert ids[r, : cfg.k_ret].tolist() == r1.tolist()
        assert ids[r, cfg.k_ret:].tolist() == r2.tolist()


def test_layer_timescales():
    """第 r 个 G 层各头的初始半衰期落在 [hl_base^r, hl_base^(r+1)] 里。"""
    m, voc, cfg = make(hl_base=4.0)
    r = 0
    for blk in m.blocks:
        if blk.kind != "G":
            continue
        hl = math.log(2) / blk.mix.A_log.exp()
        assert (hl >= 4.0 ** r * 0.999).all() and (hl <= 4.0 ** (r + 1) * 1.001).all(), r
        r += 1


def test_decay_state_formula():
    """睡 n 拍：每个 G 层的 S 乘 exp(n·g0)，卷积缓冲清零；快权重不被 reset_working 清掉。"""
    m, voc, cfg = make()
    ids = stream(voc, 60, seed=23)
    _, lib, ctx = run(m, cfg, ids, [60])
    before = {l: {k: v.clone() for k, v in st.items()} for l, st in ctx.gdn.items()}
    ctx.reset_working()
    m.decay_state(ctx, 50)
    for l, blk in enumerate(m.blocks):
        if blk.kind == "G":
            f = (50 * blk.mix.rest_rate()).exp()
            assert torch.allclose(ctx.gdn[l]["S"], before[l]["S"] * f[None, :, None, None], atol=1e-12)
            assert (ctx.gdn[l]["conv"] == 0).all()
    # 下层（字词）睡一觉忘得多、上层（生命状态）留得多
    r = [ctx.gdn[l]["S"].abs().sum() / before[l]["S"].abs().sum() for l, b in enumerate(m.blocks) if b.kind == "G"]
    assert r[0] < r[-1]


def test_identity_slots_visible_everywhere():
    """没有任何借书时，身份槽也进注意力；改身份会改输出。"""
    m, voc, cfg = make()
    ids = stream(voc, 30, seed=25)
    a, _, _ = run(m, cfg, ids, [30])
    lib = new_lib(cfg)
    ctx = m.new_ctx(1, [lib], identity=[[[V.FIRST_CHAR + 1, V.FIRST_CHAR + 2], []]])
    with torch.no_grad():
        b = m(ids[None], ctx, window=16)["logits"]
    assert (a - b).abs().max() > 1e-4


def test_teacher_hook_produces_loss_and_grad():
    """训练脚手架（词面老师）从 train/ 注入：钩子产出有限的检索损失，钥匙/卡得到梯度。老师不在模型里。"""
    from life.train.teacher import LexicalTeacher
    m, voc, cfg = make()
    m.train()
    ids = stream(voc, 120, seed=29)
    ctx = m.new_ctx(1, [new_lib(cfg)], identity=[IDENT])
    teach = LexicalTeacher(lex_dim=64, ret_temp=0.1, ret_gate=0.3)
    out = m(ids[None, :-1], ctx, targets=ids[None, 1:], window=8,
            opt={"train": True, "teacher": teach, "p_ss": 1.0, "lam_ret": 1.0})
    rl = out["aux"]["ret_loss"]
    assert rl is not None and torch.isfinite(rl)
    (out["loss"] + rl).backward()
    P = dict(m.named_parameters())
    assert P["wq_ret.weight"].grad.abs().sum() > 0 and P["wc_ret.weight"].grad.abs().sum() > 0
    assert not hasattr(m, "lex") and not hasattr(ctx.libs[0], "lex")     # 库里没有任何词面脚手架


def test_grad_clip_ignores_frozen_parameters():
    from life.train.train import learn_step

    model = torch.nn.Module()
    model.p = torch.nn.Parameter(torch.tensor([1.0]))
    model.frozen = torch.nn.Parameter(torch.tensor([1.0]), requires_grad=False)
    opt = torch.optim.SGD([model.p], lr=0.1)
    loss = model.p.sum()
    loss.backward()
    model.frozen.grad = torch.tensor([1e6])
    learn_step(model, [opt], loss, 1.0)
    assert torch.allclose(model.p.detach(), torch.tensor([0.9]))


def test_pretraining_updates_only_read_value_rows():
    """预训练值表走稀疏梯度 + SparseAdam：一步只改被读到的行，没读到的逐位不变 → 学习不随格数变慢。"""
    from life.train.train import make_opt, _step
    m, voc, cfg = make(pkm_sub=32)
    m.train()
    opts = make_opt(m, 1e-2, 0.0)
    V0 = m.mem_values.weight.data.clone()
    ids = stream(voc, 20, seed=31)
    ctx = m.new_ctx(1, [new_lib(cfg)])
    out = m(ids[None, :-1], ctx, targets=ids[None, 1:], window=8)
    _step(m, opts, out, 1.0)
    changed = (m.mem_values.weight.data != V0).any(1)
    assert 0 < int(changed.sum()) < cfg.pkm_sub ** 2          # 只改读到的行，远少于总格数


def test_growth_preserves_old_knowledge():
    """扩大格子数：旧 (i1,i2) 格子的值与旧半键行逐位不变，只往外长；长完还能跑。"""
    m, voc, cfg = make(pkm_sub=8)
    n, D = cfg.pkm_sub, cfg.d
    V0 = m.mem_values.weight.data.clone()
    k10 = m.blocks[2].ffn.k1.data.clone()
    m.grow_memory(16)
    assert torch.equal(m.mem_values.weight.data.view(16, 16, D)[:n, :n], V0.view(n, n, D))
    assert torch.equal(m.blocks[2].ffn.k1.data[:, :n], k10)
    assert m.cfg.pkm_sub == 16 and m.blocks[2].ffn.n == 16 and m.blocks[5].ffn.values[0] is m.mem_values
    ids = stream(voc, 40, seed=33)
    ctx = m.new_ctx(1, [new_lib(m.cfg)])
    with torch.no_grad():
        out = m(ids[None], ctx, window=16)
    assert torch.isfinite(out["logits"]).all()


def test_unused_slots_get_priority_and_usage_decays_it():
    """训练时没用过的格子优先权稍高（探索加成），用过就降；eval 不加成、不计数。生长后新格子使用次数为 0。"""
    m, voc, cfg = make(pkm_sub=32, pkm_explore=0.5)
    u = m.mem_values.usage
    assert (u == 0).all()
    m.train()
    ids = stream(voc, 30, seed=41)
    ctx = m.new_ctx(1, [new_lib(cfg)])
    m(ids[None], ctx, window=16)
    assert (u > 0).any() and (u == 0).any()                 # 读到的计数了，没读到的还是 0
    used = u.clone()
    m.eval()
    with torch.no_grad():
        m(ids[None], m.new_ctx(1, [new_lib(cfg)]), window=16)
    assert torch.equal(u, used)                              # eval 不计数
    # 加成公式：没用过(0) > 用过(>0)
    bonus = lambda c: cfg.pkm_explore / (1.0 + c)
    assert bonus(0) > bonus(1) > bonus(10)
    m.grow_memory(64)
    assert (m.mem_values.usage.view(64, 64)[:32, :32] == used.view(32, 32)).all()
    assert (m.mem_values.usage.view(64, 64)[32:, :] == 0).all()   # 新格子从 0 起


def test_room_routing_changes_output():
    """头就是房间：路由权重改变，输出跟着变（房间之间确实按对口程度分工，不是直接相加）。"""
    m, voc, cfg = make()
    ids = stream(voc, 40, seed=51)
    a, _, _ = run(m, cfg, ids, [40])
    g = [b.ffn.wg.weight for b in m.blocks if isinstance(b.ffn, PKMemory)]
    saved = [t.clone() for t in g]
    for t in g:
        t.data.zero_()
    b, _, _ = run(m, cfg, ids, [40])                 # 路由权重全零 = 两个房间一律对半
    for t, w in zip(g, saved):
        t.data.copy_(w)
    assert (a - b).abs().max() > 1e-6


def test_explore_bonus_only_affects_which_slots_not_weights():
    """探索加成只影响“选哪几格”；读值权重只看匹配程度：关掉加成后，同一个格子的读值权重逐位相同。"""
    m, voc, cfg = make(pkm_sub=8, pkm_k=2)
    m.train()                                        # train 模式才有加成
    torch.manual_seed(5)
    x = torch.randn(6, cfg.d, dtype=torch.float64)
    mem = m.blocks[2].ffn
    on = mem.explore
    mem.explore = 0.0
    idx0, w0, g0 = mem.lookup(x)
    mem.explore = on
    idx1, w1, g1 = mem.lookup(x)
    mem.eval()
    assert torch.equal(g0, g1)                       # 房间路由与探索加成无关
    for r in range(6):                               # 两边都选中的格子，读值权重必须逐位相同
        for h in range(cfg.pkm_heads):
            common = [c for c in idx0[r, h].tolist() if c in idx1[r, h].tolist()]
            for c in common:
                a = w0[r, h][idx0[r, h].tolist().index(c)]
                b = w1[r, h][idx1[r, h].tolist().index(c)]
                assert torch.equal(a, b), (r, h, c)


def test_grow_ffn_preserves_function():
    """FFN 加宽：输出严格不变（新神经元输出 0），库照常读写，加宽后还能训。"""
    m, voc, cfg = make(ffn=64)
    ids = stream(voc, 40, seed=53)
    a, lib1, _ = run(m, cfg, ids, [40])
    n_before = lib1.n
    assert lib1.n > 0
    old_ffn = cfg.ffn
    lower = [blk.ffn.w1.weight.data.clone() for blk in m.blocks[: cfg.n_lo] if isinstance(blk.ffn, FFN)]
    m.grow_ffn(old_ffn * 2)
    assert m.cfg.ffn == old_ffn * 2
    b, lib2, _ = run(m, cfg, ids, [40])
    assert (a - b).abs().max() < 1e-10 and lib2.n == n_before
    m.train()
    ctx = m.new_ctx(1, [new_lib(m.cfg)])
    out = m(ids[None, :-1], ctx, targets=ids[None, 1:], window=8)
    out["loss"].backward()
    for l, blk in enumerate(m.blocks):
        if isinstance(blk.ffn, FFN):
            want = old_ffn if l < cfg.n_lo else cfg.ffn
            assert blk.ffn.w1.weight.grad is not None and blk.ffn.w1.weight.shape[0] == want
    for blk, w in zip((b for b in m.blocks[: cfg.n_lo] if isinstance(b.ffn, FFN)), lower):
        assert torch.equal(blk.ffn.w1.weight.data, w)
