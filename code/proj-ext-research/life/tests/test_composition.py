"""组合泛化 Phase A（26 号核心）Step0 单元验证：造流/解析/采样/target_mask 回归/consolidate 交错。
不训模型能力，只验机制正确与防捷径；能力判据在 Phase C 预注册校准后跑。"""
import random
import torch
from life.model import vocab as V
from life.model.config import Config
from life.model.model import LifeModel
from life.model.lib import TorchLibrary
from life.run.life import Life
from life.run.sleep import WORLD_SOURCES
from life.train.stages import (_make_episode, rule_induction_stream, structure_key,
                               answer_span, parse_rule_episode)


def make_comp(seed=0, **kw):
    torch.manual_seed(seed)
    voc = V.Vocab.build("0123456789+=？。", 400)
    base = dict(vocab_size=voc.size, d=32, heads=2, dk=16, dv=16, ffn=64, chunk=8, window_max=16,
                window_train=(8, 16), card_dim=32, k_ret=2, ret_rounds=2, cand_m=8, unit_cap=12,
                min_gap=3, fan=3, hl_base=2.0, pkm_layers=(2, 5), pkm_sub=8, pkm_heads=2, pkm_k=4, pkm_dq=8)
    base.update(kw)
    cfg = Config(**base)
    m = LifeModel(cfg, voc.end_ids).eval()
    for name in ("wq_res", "age_b", "sal_b", "lvl_b", "pq"):
        torch.nn.init.normal_(getattr(m, name).weight, std=0.5)
    for blk in m.blocks:
        if blk.kind == "A":
            torch.nn.init.normal_(blk.cross.wo.weight, std=0.3)
            torch.nn.init.normal_(blk.cross.id_gate, std=1.0)
    return m.double(), voc, cfg


def comp_life(seed=0, n_eps=12, k_study=3, offsets=(0, 1, 2), **sleep):
    """库里有 n_eps 个规则归纳 episode 的 Life（online=False 只入库不学，供采样器测试）。"""
    m, voc, cfg = make_comp(seed)
    life = Life(m, voc, TorchLibrary(cfg.card_dim, torch.float64), window=16, seed=seed,
                online=False, sleep={"steps": 3, "wit_mod": 100, "meta_steps": 4, **sleep})
    rng = random.Random(seed)
    W, T = V.SPECIAL_ID["<外>"], V.SPECIAL_ID["<时>"]
    for _ in range(n_eps):
        ids, targets, off = _make_episode(voc, rng, k_study, 1, offsets)
        toks = [W] + ids + [V.STOP]
        mask = [False] + [False] * len(ids) + [False]
        for t in targets:
            mask[1 + t] = True
        life.perceive(toks, mask)
    return life, voc


def test_make_episode_structure_and_anti_copy():
    voc = V.Vocab.build("0123456789+=？。", 400)
    rng = random.Random(0)
    for _ in range(200):
        ids, targets, off = _make_episode(voc, rng, k_study=3, max_nd=1, offsets=(0, 1, 2, -1))
        s = voc.decode(ids)
        parts = [p for p in s.split("。") if p]
        assert len(parts) == 4, s                       # 3 study + 1 query
        study = [p for p in parts if "？" not in p]
        query = [p for p in parts if "？" in p]
        assert len(study) == 3 and len(query) == 1
        # offset 可从 study 反解且一致
        offs = set()
        study_nums = set()
        study_answers = set()
        for p in study:
            a, b, c = (int(x) for x in p.replace("=", "+").split("+"))
            offs.add(c - a - b); study_nums.update((a, b)); study_answers.add(c)
        assert offs == {off}
        qa, qb, qc = (int(x) for x in query[0].replace("=？", "+").split("+"))
        assert qc - qa - qb == off                      # query 同 offset
        assert qa not in study_nums and qb not in study_nums   # 操作数不重用
        assert qc not in study_answers                  # 答案不等于任何 study 答案（不可照抄）
        # targets 恰为 query 答案 token
        assert targets == answer_span(ids, voc)
        assert len(targets) == len(voc.encode(str(qc)))


def test_structure_key_and_parse_rule_episode():
    voc = V.Vocab.build("0123456789+=？。", 400)
    rng = random.Random(1)
    ids, _, off = _make_episode(voc, rng, 3, 1, (2,))
    assert parse_rule_episode(ids, voc)[0] == off
    assert structure_key(voc.encode("2+3=6。"), voc) == ("add_offset", 1)
    assert structure_key(voc.encode("hello。"), voc) is None
    # 正例：offset 一致、query 操作数∉study、答案∉study 答案
    good = voc.encode("2+3=6。4+1=6。5+2=8。7+8=？16。")
    assert parse_rule_episode(good, voc)[0] == 1
    # 混淆：study offset 不一致 → 拒绝
    mixed = voc.encode("2+3=6。4+1=7。5+2=8。7+8=？16。")
    assert parse_rule_episode(mixed, voc) is None
    # 照抄：query 答案等于某 study 答案 → 拒绝
    copyable = voc.encode("2+3=5。4+1=5。1+2=3。7+8=？5。")
    assert parse_rule_episode(copyable, voc) is None
    # 操作数重用：query 操作数在 study 出现 → 拒绝
    reuse = voc.encode("2+3=6。4+1=6。5+2=8。2+8=？11。")
    assert parse_rule_episode(reuse, voc) is None


def test_answer_span_indices():
    voc = V.Vocab.build("0123456789+=？。", 400)
    toks = voc.encode("7+2=？10。")
    span = answer_span(toks, voc)
    assert [toks[i] for i in span] == voc.encode("10")


def test_learn_replay_target_mask_backward_compat():
    """target_mask=None 与 ext 路径逐位一致：两个同种子全新 Life（权重/库/优化器/rng 全同）各跑一条路径。"""
    life1, voc = comp_life(n_eps=4, seed=0)
    life2, _ = comp_life(n_eps=4, seed=0)
    life1.online = life2.online = True
    lib = life1.lib
    j = next(j for j in range(lib.n) if lib.level[j] == 0 and lib.source[j] in WORLD_SOURCES)
    toks = list(lib.tokens[j])
    if len(toks) < 2:
        return
    ext = [True] * len(toks)
    end = lib.end_pos[j]
    l1 = life1.learn_replay(toks, ext, end)
    l2 = life2.learn_replay(toks, None, end, target_mask=ext)
    assert torch.equal(l1, l2)
    s1, s2 = life1.m.state_dict(), life2.m.state_dict()
    for k in s1:
        assert torch.equal(s1[k], s2[k]), k


def test_pick_meta_replay_query_only_and_diversity():
    life, voc = comp_life(n_eps=24, offsets=(0, 1, 2))
    picks = life.sleeper.pick_meta_replay(8)
    assert picks, "库里有 episode 应采得到"
    offs = set()
    for toks, mask, end in picks:
        parsed = parse_rule_episode(toks, voc)
        assert parsed is not None
        off, ans = parsed
        offs.add(off)
        assert set(ans) == {i for i, m in enumerate(mask) if m}   # mask 恰为 query 答案
        assert any(mask) and not all(mask)                        # study 是上下文不是目标
    assert len(offs) >= 2, "轮转采样应覆盖多个 offset（多样性）"


def test_pick_meta_replay_empty_on_non_rule_library():
    """纯算术/语言库（无 study+query 结构）不产生 meta episode，数学语言养育不受影响。"""
    m, voc, cfg = make_comp()
    life = Life(m, voc, TorchLibrary(cfg.card_dim, torch.float64), window=16, online=False,
                sleep={"meta_steps": 4, "wit_mod": 100})
    rng = random.Random(0)
    from life.train.stages import arithmetic_stream
    make = arithmetic_stream(voc, n_tokens=64, max_nd=1)
    ids, _ = make(rng)
    life.perceive([V.SPECIAL_ID["<外>"]] + ids + [V.STOP], [False] * (len(ids) + 2))
    assert life.sleeper.pick_meta_replay(4) == []


def test_consolidate_meta_interleaved_and_logged():
    life, voc = comp_life(n_eps=24, offsets=(0, 1, 2))
    life.online = True
    rec = life.sleeper.consolidate()
    assert rec is not None
    assert rec["meta_episodes"] > 0, "有 episode 应跑 meta-replay"
    assert "d_new" in rec and "pr_after" in rec