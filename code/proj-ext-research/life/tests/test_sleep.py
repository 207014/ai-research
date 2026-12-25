import json
import os
import torch
import life.run.sleep as S
from life.model import vocab as V
from life.run.life import Life
from life.run.sleep import is_witness, participation
from tests.test_model import make, new_lib

SLEEP = dict(wit_mod=2, steps=3, lr=1e-2, wit_n=6, rep_len=48)


def lived(path=None, ticks=60, seed=0, mk=None, **sleep):
    """一个过了一阵日子的 Life：库里有足够多的外界句子（够做见证和学习）。mk：传给 make 的模型参数。"""
    m, voc, cfg = make(seed, **(mk or {}))
    life = Life(m, voc, new_lib(cfg), window=16, seed=seed, max_len=8, path=path, sleep={**SLEEP, **sleep})
    life.sleep = lambda *a, **k: None                  # 未训练的模型会随机选“睡”：过日子时不让它睡，每个测试从确定的状态开始
    for i in range(ticks):
        life.tick([("<外>", "abcdefg。" if i % 2 else "hijklm。")])
    del life.sleep
    return life


def snapshot(m):
    return {k: v.clone() for k, v in m.state_dict().items()}


def test_participation_reads_collapse():
    g = torch.Generator().manual_seed(0)
    spread = torch.randn(3000, 16, generator=g)
    line = torch.randn(3000, 1, generator=g) * torch.ones(1, 16) + 1e-3 * torch.randn(3000, 16, generator=g)
    assert participation(spread) > 14 and participation(line) < 1.1


def test_witness_split_is_stable_and_never_trained():
    hits = [j for j in range(2000) if is_witness(j, 10)]
    assert 150 < len(hits) < 250 and hits == [j for j in range(2000) if is_witness(j, 10)]
    life = lived(ticks=50)
    sl, lib = life.sleeper, life.lib
    chain = [j for j in range(len(lib.level)) if lib.level[j] == 0]
    world = [j for j in chain if lib.source[j] in S.WORLD_SOURCES]
    assert any(is_witness(j, sl.wit_mod) for j in world) and any(not is_witness(j, sl.wit_mod) for j in world)
    for j in world[:12]:
        toks, ext = sl.episode(j)
        want_t, want_e, k = [], [], j                          # 独立重写一遍：沿同一层往后接，跳过见证句，来源在外界集合里的才算学习目标
        while k >= 0 and len(want_t) < sl.rep_len + 1:
            if not is_witness(k, sl.wit_mod):
                want_t += lib.tokens[k]
                want_e += [lib.source[k] in S.WORLD_SOURCES] * len(lib.tokens[k])
            k = lib.nxt[k]
        assert toks == want_t[: sl.rep_len + 1] and ext == want_e[: sl.rep_len + 1]
    assert any(not all(sl.episode(j)[1]) for j in world), "自己说的、想的句子应当出现在上下文里，但不是学习目标"


def test_sleep_scope_upper_and_read_rows():
    """学习范围：下层与建卡头逐位不变（库一生有效）；值表只改被读到的行（稀疏梯度，远少于总格数）；
    变化的稠密参数都在 upper_params 里。学习不改旧条目；库里新增的只可能是做梦的原型（标“想”）。
    值表用 32（1024 格）让稀疏性可观测：重放读到的行远少于总格数。
    gate=False：本测试量的是学习范围机制；lr=1e-2 在未训练玩具上会触发逆熵门回滚（门另有专测）。"""
    life = lived(mk=dict(pkm_sub=32), gate=False)
    before = snapshot(life.m)
    lib = life.lib
    n0 = lib.n
    old = [(list(lib.tokens[j]), lib.end_pos[j], lib.source[j], lib.sal[j]) for j in range(n0)]
    up = {n for n, p in life.m.named_parameters() if any(p is q for q in S.upper_params(life.m))}
    rec = life.sleeper.consolidate()
    assert rec is not None and rec["episodes"] > 0
    for j in range(n0):                                    # 旧条目逐位不动（sal 也不动：重放是只读的）
        assert (list(lib.tokens[j]), lib.end_pos[j], lib.source[j], lib.sal[j]) == old[j], j
    for j in range(n0, lib.n):
        assert lib.source[j] == V.SRC_THOUGHT              # 新增的只有原型
    after = life.m.state_dict()
    for k in ("emb.weight", "fnorm.weight", "ret_norm.weight", "wc_ret.weight", "wq_ret.weight",
              "blocks.0.mix.wq.weight", "blocks.0.ffn.w1.weight", "blocks.1.mix.wq.weight"):
        assert torch.equal(after[k], before[k]), k
    changed = [k for k in up if not torch.equal(after[k], before[k])]
    assert changed, "睡一觉上层应当学到东西"
    rows_changed = (after["mem_values.weight"] != before["mem_values.weight"]).any(1)
    assert 0 < int(rows_changed.sum()) < life.m.cfg.pkm_sub ** 2


def test_sleep_uses_daytime_rule():
    """睡眠与白天同一条学习规则：AdamW + SparseAdam + 裁剪。lr 很小的一觉权重改动应当很小（裸 SGD 大步长会炸）。
    只比权重，不比 buffer——usage 是训练态读计数，重放前向会累加，不是权重改动。"""
    life = lived(lr=1e-6)
    pname = {n for n, _ in life.m.named_parameters()}
    before = {k: v.clone() for k, v in life.m.state_dict().items() if k in pname}
    rec = life.sleeper.consolidate()
    assert rec is not None
    after = life.m.state_dict()
    delta = max((after[k] - before[k]).abs().max().item() for k in before)
    assert delta < 1e-4, f"lr=1e-6 的一步不该有大改动，实际 {delta}"


def test_library_still_valid_after_sleep():
    """睡后用新权重把同一段流从头算一遍：0 层条目的卡和内容与库里存的一致（下层、建卡的头没动）。"""
    life = lived(ticks=40)
    life.sleeper.consolidate()
    m = life.m
    stream = torch.tensor([[V.FIRST_CHAR + 1 + (i * 7) % 20 for i in range(80)]])
    stream[0, 9::10] = V.FIRST_CHAR + 24                                  # 句末符号之类，保证切出句子
    lib_a, lib_b = new_lib(m.cfg), new_lib(m.cfg)
    after = {k: v.clone() for k, v in m.state_dict().items()}
    for lib in (lib_a, lib_b):
        ctx = m.new_ctx(1, [lib])
        with torch.no_grad():
            m(stream, ctx, window=16)
        m.mem_values.weight.data.add_(1.0)
    m.load_state_dict(after)
    n0 = [j for j in range(lib_a.n) if lib_a.level[j] == 0]
    assert n0 and all(torch.equal(lib_a.content[j], lib_b.content[j]) and torch.equal(lib_a._all_cards()[j], lib_b._all_cards()[j]) for j in n0)


def test_atomic_save_and_resume(tmp_path):
    life = lived(path=str(tmp_path))
    life.sleeper.consolidate()
    life.save()
    files = os.listdir(tmp_path)
    assert "weights.pt" in files and not any(f.endswith(".tmp") for f in files)
    rec = [json.loads(l) for l in open(tmp_path / "sleep_log.jsonl", encoding="utf-8")]
    assert rec and rec[-1]["episodes"] > 0 and "d_new" in rec[-1] and "pr_after" in rec[-1]   # 见证只记账
    m2, voc, cfg = make(seed=1)                                           # 另一份不同初始化的模型，载入后与睡后的权重逐位一致
    life2 = Life(m2, voc, new_lib(cfg), window=16, path=str(tmp_path))
    for k, v in life.m.state_dict().items():
        assert torch.equal(life2.m.state_dict()[k], v), k


def test_nothing_to_learn_means_no_change():
    """没有可学的材料（全是见证句）：不改权重。"""
    life = lived(ticks=6, wit_mod=1)                       # 每句都是见证句 → 没有学习目标
    before = snapshot(life.m)
    assert life.sleeper.consolidate() is None
    assert all(torch.equal(v, before[k]) for k, v in life.m.state_dict().items())


def test_sleep_writes_only_from_world_sources():
    """学习目标只来自外界来源；自己说的、想的不进学习。"""
    life = lived(ticks=50)
    lib = life.lib
    for j in life.pick_replay(5, sources=S.WORLD_SOURCES):
        assert lib.level[j] == 0 and lib.source[j] in S.WORLD_SOURCES
        toks, ext = life.sleeper.episode(j)
        assert len(toks) == len(ext)


def test_replay_skips_witness_before_sampling():
    """先剔除见证句再抽：库里有能学的句子就一定抽得到，不会因为“抽到的那几句恰好都是见证句”而一句不剩。"""
    life = lived(ticks=60)
    sl, lib = life.sleeper, life.lib
    learnable = [j for j in range(len(lib.level)) if lib.level[j] == 0 and lib.source[j] in S.WORLD_SOURCES and not is_witness(j, sl.wit_mod)]
    assert learnable
    for _ in range(20):                                              # 抽 20 次，没有一次是空的、没有一次混进见证句
        picks = life.pick_replay(3, sources=S.WORLD_SOURCES, keep=lambda j: not is_witness(j, sl.wit_mod))
        assert picks and all(not is_witness(j, sl.wit_mod) for j in picks)


def test_upper_params_boundary():
    """可终身学习的只有上层；emb、输出层、建卡头、下层一律冻（它们一动，库里存的卡和激活就失效）。"""
    life = lived(ticks=10)
    m = life.m
    names = {id(p): n for n, p in m.named_parameters()}
    up = set(names[id(p)] for p in S.upper_params(m))
    for name in ("emb.weight", "fnorm.weight", "ret_norm.weight", "wc_ret.weight", "wq_ret.weight",
                 "blocks.0.mix.wq.weight", "blocks.1.ffn.w1.weight"):
        assert name not in up, name
    for name in ("mem_values.weight", "mem_kv.wK.weight", "blocks.2.mix.wq.weight", "blocks.7.ffn.w1.weight", "age_b.weight"):
        assert name in up, name


def test_sleep_no_gate_always_applies(monkeypatch):
    """没有门：即使见证变差也照样应用——d_new 如实记账为负。防伤害靠规则，不靠拦路。"""
    life = lived()
    from life.run import life as L
    real_learn = L.learn_step
    monkeypatch.setattr(L, "learn_step", lambda m, opts, loss, clip: real_learn(m, opts, -loss, clip))
    calls = 0
    def measure(_):
        nonlocal calls
        calls += 1
        return torch.tensor([1.0 if calls == 1 else 2.0], dtype=torch.float64), torch.ones(3, life.cfg.d, dtype=torch.float64)
    monkeypatch.setattr(life.sleeper, "measure", measure)
    before = snapshot(life.m)
    rec = life.sleeper.consolidate()
    assert rec is not None and rec["d_new"] == -1.0
    after = life.m.state_dict()
    assert any(not torch.equal(after[k], v) for k, v in before.items())


def test_calls_and_co_counts_recorded_at_runtime():
    """运行时真被借回的条目：sal 低 5 位调用计数 +1，同一查询一起借回的记共现；训练模式不记。"""
    life = lived(ticks=80)
    lib = life.lib
    assert lib.co_counts, "过了 80 拍应当有共现记录"
    assert all(a < b for a, b in lib.co_counts)
    assert any((s & 31) > 0 for s in lib.sal), "应当有条目被调用过"
    # 重要度位不被调用计数破坏：高 3 位只由 _finish 写
    life2 = lived(ticks=10)
    before_sal = list(life2.lib.sal)
    life2.m.train()
    ids = torch.tensor([[V.FIRST_CHAR + 1 + (i * 7) % 20 for i in range(40)]])
    with torch.no_grad():
        life2.m(ids, life2.ctx, window=16)
    life2.m.eval()
    assert all((a & 31) == (b & 31) for a, b in zip(life2.lib.sal, before_sal))   # 训练不记调用


def test_dream_prototypes_from_co_retrieved_similar_pairs():
    """做梦：共现 >= 阈值且卡余弦 >= tau 的对 → 原型。公式与归组相同；标“想”、指针回原文、只加不删；
    不共现的相近对不做梦；原型不进学习取材。"""
    life = lived(ticks=80)
    lib, sl = life.lib, life.sleeper
    sl.dream_min_co, sl.dream_tau = 1, -1.0                # 放宽到“只要共现就做梦”，验证机制
    n0 = lib.n
    before_entries = [(list(lib.tokens[j]), lib.end_pos[j], lib.source[j]) for j in range(n0)]
    protos = sl.dream()
    assert protos, "有共现对就应当生成原型"
    assert lib.n == n0 + len(protos)                       # 只加不删
    for j in range(n0):                                    # 旧条目逐位不动
        assert (list(lib.tokens[j]), lib.end_pos[j], lib.source[j]) == before_entries[j]
    for p in protos:
        assert lib.source[p] == V.SRC_THOUGHT and lib.level[p] == 0 and lib.ptr[p] >= 0
        assert lib.source[lib.ptr[p]] in S.WORLD_SOURCES   # 指针指向真实经历
        assert lib.tokens[p] == []
        a, b = lib.ptr[p], None
        # 卡 = 两父卡和归一（与 _close 同公式）：用共现表找到这对
        pairs = [(x, y) for (x, y), c in lib.co_counts.items() if c >= 1 and x == a]
        assert pairs
    # 原型不被学习取材碰
    for j in life.pick_replay(10, sources=S.WORLD_SOURCES):
        assert j not in protos
    # 提高共现阈值到不可能 → 不做梦
    sl.dream_min_co = 10 ** 9
    assert sl.dream() == []


def test_dream_requires_similarity():
    """向量不近的对，即使共现也不做梦（tau 把关）。"""
    life = lived(ticks=80)
    life.sleeper.dream_min_co, life.sleeper.dream_tau = 1, 1.01    # 余弦不可能 > 1
    assert life.sleeper.dream() == []