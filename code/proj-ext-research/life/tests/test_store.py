import os
import numpy as np
import pytest
import torch
from life.model import vocab as V
from life.model.lib import TorchLibrary
from life.model.model import _quant_rows
from life.run.rustlib import RustLibrary
from tests.test_model import IDENT, make, stream

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(os.path.dirname(__file__), "..", "store", "target", "release", "life_store.dll")),
                                reason="先在 store/ 里 cargo build --release")
D = 32


def fill(libs, n=300, seed=0):
    rnd = np.random.RandomState(seed)
    for i in range(n):
        card = torch.from_numpy(rnd.randint(-100, 101, D) / 32.0)
        toks = rnd.randint(V.FIRST_CHAR, V.FIRST_CHAR + 20, rnd.randint(0, 12)).tolist()
        content = _quant_rows(torch.from_numpy(rnd.randn(rnd.randint(0, 5), D)))
        src, lv = int(rnd.randint(0, 5)), int(rnd.randint(0, 3))
        for lib in libs:
            lib.append(toks, card, content, 3 * i, src, 0, -1, lv)


def test_empty_library_cards_and_model_forward(tmp_path):
    rl, tl = RustLibrary(str(tmp_path / "s"), D, 32.0, dtype=torch.float64), TorchLibrary(D, torch.float64)
    try:
        ids = torch.tensor([[-1, -1]])
        assert torch.equal(rl.cards(ids), tl.cards(ids))
        assert torch.count_nonzero(tl.cards(ids)) == 0
        m, voc, cfg = make()
        for lib in (rl, tl):
            ctx = m.new_ctx(1, [lib])
            with torch.no_grad():
                out = m(torch.tensor([[V.SPECIAL_ID["<外>"]] + voc.encode("abc。")]), ctx, window=16)
            assert torch.isfinite(out["logits"]).all()
    finally:
        rl.close()


def test_candidates_equal_torch(tmp_path):
    rl, tl = RustLibrary(str(tmp_path / "s"), D, 32.0, dtype=torch.float64), TorchLibrary(D, torch.float64)
    fill([rl, tl])
    tl.detach()
    assert rl.n == tl.n == 300
    rnd = np.random.RandomState(5)
    q = torch.from_numpy(rnd.randint(-100, 101, (7, D)) / 32.0)
    cut = torch.tensor([-1, 0, 10, 100, 400, 899, 2000])
    ir, dr = rl.candidates(q, cut, 16)
    it, dt = tl.candidates(q, cut, 16)
    assert (ir == it).all() and (dr - dt).abs().max() < 1e-12
    for j in (0, 17, 299):
        assert rl.tokens[j] == tl.tokens[j] and rl.end_pos[j] == tl.end_pos[j] and rl.source[j] == tl.source[j]
    assert [rl.prefix_len(c) for c in cut.tolist()] == [tl.prefix_len(c) for c in cut.tolist()]


def test_content_level_next_are_identical_to_torch(tmp_path):
    """内容取回来与存进去的逐位相同；层级、同层的下一条、带下一句的取回规则与内存库一致。"""
    rl, tl = RustLibrary(str(tmp_path / "s"), D, 32.0, dtype=torch.float64), TorchLibrary(D, torch.float64)
    fill([rl, tl])
    tl.detach()
    for j in range(300):
        assert torch.equal(rl.content[j], tl.content[j]), j
        assert rl.level[j] == tl.level[j] and rl.nxt[j] == tl.nxt[j], j
    ids = torch.tensor([[3, -1, 40, 299], [5, 6, 7, 120]])
    assert torch.equal(rl.cards(ids), tl.cards(ids))
    for p in (0, 10, 500, 10 ** 6):
        a, b = rl.fetch(ids[0].tolist() + ids[1].tolist(), p), tl.fetch(ids[0].tolist() + ids[1].tolist(), p)
        assert all((x is None and y is None) or torch.equal(x, y) for x, y in zip(a, b))
    assert torch.equal(rl.meta(ids)[2], tl.meta(ids)[2])


def test_persistence_and_crash_recovery(tmp_path):
    path = str(tmp_path / "s")
    rl = RustLibrary(path, D, 32.0, dtype=torch.float64)
    fill([rl], 49)
    rl.set_sal(7, 200)
    rl.append([V.FIRST_CHAR + 2, V.FIRST_CHAR + 3], torch.zeros(D, dtype=torch.float64), torch.ones(2, D, dtype=torch.float64), 10 ** 5, 0, 0, -1, 0)
    n_tok, last = list(rl.tokens[49]), rl.content[49].clone()
    rl.close()
    rl = RustLibrary(path, D, 32.0, dtype=torch.float64)
    assert rl.n == 50 and rl.sal[7] == 200 and rl.tokens[49] == n_tok and torch.equal(rl.content[49], last)
    rl.close()
    log = os.path.join(path, "log.bin")
    with open(log, "r+b") as f:                       # 模拟被强杀：最后一条记录写了一半
        f.truncate(os.path.getsize(log) - 5)
    rl = RustLibrary(path, D, 32.0, dtype=torch.float64)
    assert rl.n == 49 and rl.dropped_bytes > 0 and rl.sal[7] == 200
    rl.append([V.FIRST_CHAR], torch.zeros(D, dtype=torch.float64), torch.zeros(0, D, dtype=torch.float64), 10 ** 6, 0, 0, -1, 0)   # 恢复后能继续写
    assert rl.n == 50
    rl.close()


def test_bump_calls_identical_to_torch(tmp_path):
    """sal 字节分工（高 3 位重要度 / 低 5 位调用计数）两库一致：bump 只动低 5 位、31 饱和、重要度位保留。"""
    rl, tl = RustLibrary(str(tmp_path / "s"), D, 32.0, dtype=torch.float64), TorchLibrary(D, torch.float64)
    fill([rl, tl], 20)
    for lib in (rl, tl):
        lib.set_sal(3, 0xE0)                       # 重要度满档、计数 0
        for _ in range(40):                        # 超过 31 → 饱和
            lib.bump_calls(3)
        lib.bump_calls(5)
        lib.set_sal(7, 200)                        # 200 = 0xC8：重要度 6、计数 8
        lib.bump_calls(7)
    assert rl.sal[3] == tl.sal[3] == (0xE0 | 31)
    assert rl.sal[5] == tl.sal[5] == 1
    assert rl.sal[7] == tl.sal[7] == 201
    rl.close()


def test_model_with_rust_library_equals_torch_library(tmp_path):
    """同一个模型接 Rust 库和接内存库：逐位一致（含两轮检索、分层收组、带下一句的借书）。"""
    m, voc, cfg = make()
    ids = stream(voc, 200, seed=4, with_types=True)
    outs = []
    for lib in (TorchLibrary(cfg.card_dim, torch.float64), RustLibrary(str(tmp_path / "s"), cfg.card_dim, cfg.card_q, dtype=torch.float64)):
        ctx = m.new_ctx(1, [lib], identity=[IDENT])
        with torch.no_grad():
            lg = torch.cat([m(ids[None, a:a + 20], ctx, window=16)["logits"] for a in range(0, 200, 20)], 1)
        outs.append((lg, lib))
    (a, la), (b, lb) = outs
    assert la.n == lb.n > 10 and max(la.level) >= 1
    assert (a - b).abs().max() < 1e-8
    lb.close()
