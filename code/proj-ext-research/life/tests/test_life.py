import json
import pytest
import torch
from life.model import vocab as V
from life.model.lib import TorchLibrary
from life.run.life import Life, Tick
from tests.test_model import make, new_lib


def new_life(seed=0, mk=None, **kw):
    m, voc, cfg = make(seed, **(mk or {}))
    return Life(m, voc, new_lib(cfg), window=16, seed=seed, max_len=10, **kw), voc


def test_ticks_run_and_write_library():
    life, voc = new_life()
    modes = set()
    for i in range(40):
        tk = life.tick([("<外>", "abc。")] if i % 3 == 0 else None)
        modes.add(tk.mode)
        assert tk.mode in V.SPECIALS
    assert len(life.lib.tokens) > 10 and life.ctx.pos > 100
    assert len(modes) >= 2                         # 未训练的模型也不会永远只出一种模式
    assert V.SRC_WORLD in set(life.lib.source)


def test_birth_identity_is_frozen_once():
    life, voc = new_life()
    life.birth("abc。")
    assert life.identity[0] == voc.encode("abc。") and life.ctx.identity[0][0] == life.identity[0]
    with pytest.raises(RuntimeError):
        life.birth("xyz。")


def test_promote_rule_needs_world_pointer(tmp_path):
    life, voc = new_life(path=str(tmp_path))
    life.birth("abc。")
    for i in range(30):
        life.tick([("<外>", "abcdef。")])
    lib = life.lib
    said = [j for j in range(len(lib.source)) if lib.source[j] == V.SRC_SAID]
    if said:
        with pytest.raises(ValueError):            # “说”的句子不能提成身份
            life.promote_identity(said[0])
    life.sleep()                                   # 睡眠里写的“想”带指针，指向外感原文
    thought = [j for j in range(len(lib.source)) if lib.source[j] == V.SRC_THOUGHT and lib.ptr[j] >= 0]
    assert thought, "睡眠应当写下带指针的“想”"
    assert lib.source[lib.ptr[thought[-1]]] in (V.SRC_WORLD, V.SRC_BODY, V.SRC_RESULT)
    life.promote_identity(thought[-1])
    assert life.identity[1] == lib.tokens[thought[-1]]
    assert json.load(open(tmp_path / "identity.json", encoding="utf-8"))["identity"][1] == life.identity[1]
    # 没有指针的“想”（醒着想的）不能提成身份
    lib.append([V.FIRST_CHAR + 1], torch.zeros(life.cfg.card_dim, dtype=torch.float64), torch.zeros(1, life.cfg.d, dtype=torch.float64),
               life.ctx.pos + 5, V.SRC_THOUGHT, 0, -1)
    with pytest.raises(ValueError):
        life.promote_identity(len(lib.source) - 1)


def test_sleep_clears_working_memory_keeps_library_and_life_state():
    life, voc = new_life()
    for i in range(30):
        life.tick([("<外>", "abcdef。")])
    n_before, pos = len(life.lib.tokens), life.ctx.pos
    S = {l: st["S"].abs().sum().item() for l, st in life.ctx.gdn.items()}
    life.sleep()
    assert len(life.lib.tokens) >= n_before             # 库没少
    assert life.ctx.reset_pos > pos                     # 工作记忆在睡眠里被清过，醒来后位置接着走
    assert life.ctx.write is True and life.ctx.gdn      # 快权重（生命状态）睡眠不清，只衰减
    top = max(S)                                        # 最上面的 G 层：遗忘最慢，睡一觉后还留着相当一部分
    assert life.ctx.gdn[top]["S"].abs().sum().item() > 0.1 * S[top]
    # 睡眠里重读旧事不入库：新增的只有概括（“想”，0 层）和收组产生的上层条目
    new = range(n_before, len(life.lib.tokens))
    assert all(life.lib.source[j] == V.SRC_THOUGHT or life.lib.level[j] >= 1 for j in new)


def test_resume_continues_after_last_entry():
    life, voc = new_life()
    for i in range(20):
        life.tick([("<外>", "abc。")])
    last = life.lib.end_pos[len(life.lib.end_pos) - 1]
    life2 = Life(life.m, voc, life.lib, window=16)
    assert life2.ctx.pos == last + 1 and life2.ctx.reset_pos == last + 1


def test_wait_and_time_token(monkeypatch):
    life, voc = new_life()
    seen = []
    script = iter([Tick("<等2>", wait=4), Tick("<静>")])

    def fake_tick(items=None):
        seen.append(items)
        return next(script, Tick("<静>"))
    monkeypatch.setattr(life, "tick", fake_tick)

    class W:
        def __init__(self):
            self.n = 0

        def step(self, prev):
            self.n += 1
            return [("<外>", "hi")] if self.n == 4 else []
    w = W()
    life.run(w, 6)
    # 第一拍选了“等”，外壳数着时间：第 4 次 step 来了东西就醒，醒来时带一个 <时> 项
    assert w.n >= 4
    wake = [it for it in seen if it and it[0][0] == "<时>"]
    assert wake and wake[0][1][0] == "<外>"


def _external(voc, text="abc。"):
    ids = voc.encode(text)
    return [V.SPECIAL_ID["<外>"]] + ids + [V.STOP, V.SELF], [False] + [True] * len(ids) + [False, False]


def test_online_learning_updates_only_external_targets_and_read_rows():
    from life.model.memory import PKMemory
    from life.run.sleep import upper_params

    life, voc = new_life(mk=dict(pkm_sub=32), sleep=dict(lr=1e-2, wit_mod=100))
    toks, mask = _external(voc)
    before = {n: p.detach().clone() for n, p in life.m.named_parameters()}
    mems = [b.ffn for b in life.m.blocks if isinstance(b.ffn, PKMemory)]
    for mm in mems:
        mm.record = []
    try:
        life.perceive(toks, mask)
        read = torch.unique(torch.cat([r.reshape(-1) for mm in mems for r in mm.record]))
    finally:
        for mm in mems:
            mm.record = None
    assert life.online_steps == 1
    up = {n for n, p in life.m.named_parameters() if any(p is q for q in upper_params(life.m))}
    assert any(not torch.equal(p, before[n]) for n, p in life.m.named_parameters() if n in up)
    assert all(torch.equal(p, before[n]) for n, p in life.m.named_parameters() if n not in up)
    changed = (life.m.mem_values.weight.detach() != before["mem_values.weight"]).any(1)
    used = torch.zeros_like(changed)
    used[read] = True
    assert 0 < int(changed.sum()) < changed.numel()
    assert not (changed & ~used).any()


def test_self_generated_tokens_do_not_update_weights():
    life, voc = new_life(sleep=dict(wit_mod=100))
    life.sleep = lambda *a, **k: None
    life.perceive(*_external(voc))
    before = {n: p.detach().clone() for n, p in life.m.named_parameters()}
    steps = life.online_steps
    life.tick(None)
    assert life.online_steps == steps
    assert all(torch.equal(p, before[n]) for n, p in life.m.named_parameters())


def test_online_false_freezes_learning_but_keeps_life_moving():
    life, voc = new_life(online=False, sleep=dict(wit_mod=100, steps=3))
    before = {n: p.detach().clone() for n, p in life.m.named_parameters()}
    life.perceive(*_external(voc))
    life.perceive(*_external(voc, "defg。"))
    assert life.online_steps == 0 and life.lib.n > 0 and life.ctx.pos > 0
    assert all(torch.equal(p, before[n]) for n, p in life.m.named_parameters())
    rec = life.sleeper.consolidate()
    assert rec is not None
    assert all(torch.equal(p, before[n]) for n, p in life.m.named_parameters())


def test_online_false_matches_feed_bit_exact():
    a, voc = new_life(online=False)
    b, _ = new_life(online=False)
    toks, mask = _external(voc, "abcdef。")
    want = b.feed(toks)
    got = a.perceive(toks, mask)
    assert torch.equal(got, want)
    assert a.online_steps == b.online_steps == 0
    assert a.ctx.pos == b.ctx.pos
    assert a.lib.tokens == b.lib.tokens and a.lib.end_pos == b.lib.end_pos
    assert a.lib.source == b.lib.source and a.lib.sal == b.lib.sal
    assert all(torch.equal(a.lib.content[j], b.lib.content[j]) for j in range(a.lib.n))
    assert all(torch.equal(a.lib._all_cards()[j], b.lib._all_cards()[j]) for j in range(a.lib.n))
    assert all(torch.equal(a.ctx.gdn[l][k], b.ctx.gdn[l][k]) for l in a.ctx.gdn for k in a.ctx.gdn[l])


def test_full_state_resume_is_bit_exact_and_continues(tmp_path):
    life, voc = new_life(path=str(tmp_path), sleep=dict(wit_mod=100, steps=3))
    life.birth("abc。")
    for _ in range(3):
        life.tick([("<外>", "abcdef。")])
    life.save()
    steps, pos, tail = life.online_steps, life.ctx.pos, list(life.tail)
    m2, voc2, cfg2 = make(seed=99)
    life2 = Life(m2, voc2, new_lib(cfg2), path=str(tmp_path))
    assert life2.online_steps == steps and life2.ctx.pos == pos and life2.tail == tail
    assert torch.equal(life2.rng.get_state(), life.rng.get_state())
    assert life2.lib.tokens == life.lib.tokens and life2.lib.end_pos == life.lib.end_pos
    for k, v in life.m.state_dict().items():
        assert torch.equal(v, life2.m.state_dict()[k]), k
    toks, mask = _external(voc, "xyz。")
    life.perceive(toks, mask)
    life2.perceive(toks, mask)
    assert life2.online_steps == life.online_steps == steps + 1
    for k, v in life.m.state_dict().items():
        assert torch.equal(v, life2.m.state_dict()[k]), k
    assert life2.lib.tokens == life.lib.tokens and life2.lib.end_pos == life.lib.end_pos


def test_sleep_saves_call_recording_enabled(tmp_path):
    life, voc = new_life(path=str(tmp_path), sleep=dict(wit_mod=100, steps=3))
    for _ in range(20):
        life.tick([("<外>", "abcdef。")])
    life.sleep()
    saved = torch.load(tmp_path / "life_state.pt", weights_only=False)
    assert saved["ctx"]["record_calls"] is True
    m2, voc2, cfg2 = make(seed=1)
    life2 = Life(m2, voc2, new_lib(cfg2), path=str(tmp_path))
    assert life2.ctx.record_calls is True


def test_growth_migrates_optimizer_state_and_continues():
    life, voc = new_life(mk=dict(pkm_sub=8), sleep=dict(lr=1e-2, wit_mod=100))
    life.perceive(*_external(voc))
    old_v = life.m.mem_values.weight.detach().clone()
    old_avg = life.opts[1].state[life.m.mem_values.weight]["exp_avg"].to_dense().clone()
    life.grow_memory(16)
    new_v = life.m.mem_values.weight.detach().view(16, 16, life.cfg.d)
    assert torch.equal(new_v[:8, :8], old_v.view(8, 8, life.cfg.d))
    new_avg = life.opts[1].state[life.m.mem_values.weight]["exp_avg"].to_dense().view(16, 16, life.cfg.d)
    delta = (new_avg[:8, :8] - old_avg.view(8, 8, life.cfg.d)).abs()
    assert torch.equal(new_avg[:8, :8], old_avg.view(8, 8, life.cfg.d)), (delta.max().item(), int((delta > 0).sum()))
    assert torch.count_nonzero(new_avg[8:]) == 0 and torch.count_nonzero(new_avg[:, 8:]) == 0
    life.perceive(*_external(voc, "defg。"))
    assert life.online_steps == 2 and torch.isfinite(life.m.mem_values.weight).all()

    old_ffn = life.cfg.ffn
    lower = [(l, b.ffn.w1.weight.detach().clone()) for l, b in enumerate(life.m.blocks[: life.cfg.n_lo])
             if hasattr(b.ffn, "w1")]
    name = "blocks.3.ffn.w1.weight"
    old_w = dict(life.m.named_parameters())[name].detach().clone()
    old_dense = life.opts[0].state[dict(life.m.named_parameters())[name]]["exp_avg"].clone()
    life.grow_ffn(old_ffn * 2)
    params = dict(life.m.named_parameters())
    assert torch.equal(params[name].detach()[:old_ffn], old_w)
    assert torch.equal(life.opts[0].state[params[name]]["exp_avg"][:old_ffn], old_dense)
    for l, w in lower:
        assert torch.equal(life.m.blocks[l].ffn.w1.weight.detach(), w)
    life.perceive(*_external(voc, "hijk。"))
    assert life.online_steps == 3 and torch.isfinite(params[name]).all()


def test_dream_works_with_rust_library(tmp_path):
    from life.run.rustlib import RustLibrary

    m, voc, cfg = make(seed=4)
    lib = RustLibrary(str(tmp_path / "store"), card_dim=cfg.card_dim, dtype=torch.float64)
    try:
        life = Life(m, voc, lib, window=16, seed=4, max_len=8,
                    sleep=dict(dream_min_co=2, dream_tau=0.5))
        card = torch.full((cfg.card_dim,), 0.25, dtype=torch.float64)
        content = torch.ones(1, cfg.d, dtype=torch.float64)
        lib.append(voc.encode("a。"), card, content, 1, V.SRC_WORLD)
        lib.append(voc.encode("b。"), card, content, 2, V.SRC_WORLD)
        lib.co_counts[(0, 1)] = 2
        out = life.sleeper.dream()
        assert len(out) == 1
        assert lib.source[out[0]] == V.SRC_THOUGHT and lib.ptr[out[0]] in (0, 1)
    finally:
        lib.close()


def test_time_grounded_streaming_learning():
    """现实时间作为持续接地感知进同一输入/学习口：时间被存为外部经历、在线学习更新上层、下层冻结。"""
    from life.train.data import real_time_tokens
    from life.run.sleep import upper_params

    life, voc = new_life(sleep=dict(wit_mod=100))
    tt = real_time_tokens(voc)                            # 数字/冒号走字节回退，仍是合法内容 token
    ext = voc.encode("abc。")
    W, T = V.SPECIAL_ID["<外>"], V.SPECIAL_ID["<时>"]
    toks = [T] + tt + [V.STOP, W] + ext + [V.STOP, V.SELF]
    mask = [False] + [True] * len(tt) + [False, False] + [True] * len(ext) + [False, False]
    before = {n: p.detach().clone() for n, p in life.m.named_parameters()}
    life.perceive(toks, mask)
    assert life.online_steps == 1
    assert V.SRC_TIME in set(life.lib.source)             # 时间被吸收为外部经历（接地）
    up = {n for n, p in life.m.named_parameters() if any(p is q for q in upper_params(life.m))}
    assert any(not torch.equal(p, before[n]) for n, p in life.m.named_parameters() if n in up)
    assert all(torch.equal(p, before[n]) for n, p in life.m.named_parameters() if n not in up)
