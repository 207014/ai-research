"""走 store/ 的 Rust 库（只追加日志 + 精确 int8 近邻 + 崩溃恢复）。和 TorchLibrary 同一接口；运行时用，
不支持训练里的反向和词面老师。内容按行存成 int8 + 每行一个 2 的幂指数，取回来与模型存进去的逐位相同。"""
import ctypes
import os
import numpy as np
import torch

from life.model.lib import row_exp


class _View:
    """像列表一样按下标取库里某一项（走 Rust 库）。负下标按 Python 列表规则解析（[-1] = 最后一条）。"""

    def __init__(self, get, length):
        self.get, self.length = get, length

    def __getitem__(self, j):
        if isinstance(j, slice):
            rng = range(*j.indices(self.length()))
            return [self.get(int(k)) for k in rng]
        if j < 0:
            j += self.length()
        return self.get(int(j))

    def __len__(self):
        return self.length()


class RustLibrary:
    NONE = 2 ** 64 - 1

    def __init__(self, path, card_dim=256, card_q=32.0, sync_every=1, dtype=torch.float32, dll=None):
        dll = dll or os.path.join(os.path.dirname(__file__), "..", "..", "store", "target", "release", "life_store.dll")
        L = self.L = ctypes.CDLL(os.path.abspath(dll))
        c = ctypes
        P = c.c_void_p
        L.ls_open.restype = P
        L.ls_open.argtypes = [c.c_char_p, c.c_uint32, c.POINTER(c.c_int32)]
        L.ls_close.argtypes = [P]
        L.ls_len.restype, L.ls_len.argtypes = c.c_uint64, [P]
        L.ls_dropped_bytes.restype, L.ls_dropped_bytes.argtypes = c.c_uint64, [P]
        L.ls_set_sync.argtypes = [P, c.c_uint32]
        L.ls_sync.restype, L.ls_sync.argtypes = c.c_int32, [P]
        L.ls_append.restype = c.c_int64
        L.ls_append.argtypes = [P, P, c.c_uint32, P, P, P, c.c_uint32, c.c_uint64, c.c_uint8, c.c_uint8, c.c_uint8, c.c_uint8, c.c_uint64]
        L.ls_set_salience.restype, L.ls_set_salience.argtypes = c.c_int32, [P, c.c_uint64, c.c_uint8]
        L.ls_meta.restype = c.c_int32
        L.ls_meta.argtypes = [P, c.c_uint64] + [P] * 9
        L.ls_tokens.restype, L.ls_tokens.argtypes = c.c_int32, [P, c.c_uint64, P, c.c_uint32]
        L.ls_card.restype, L.ls_card.argtypes = c.c_int32, [P, c.c_uint64, P]
        L.ls_content.restype, L.ls_content.argtypes = c.c_int32, [P, c.c_uint64, P, P, c.c_uint32]
        L.ls_search_batch.restype = c.c_int32
        L.ls_search_batch.argtypes = [P, P, c.c_uint32, c.c_uint32, P, P, P]
        L.ls_prefix_len.restype, L.ls_prefix_len.argtypes = c.c_uint64, [P, c.c_uint64]
        os.makedirs(path, exist_ok=True)
        err = c.c_int32(0)
        self.h = L.ls_open(os.fsencode(path), card_dim, c.byref(err))
        if not self.h:
            raise RuntimeError(f"ls_open 失败，错误码 {err.value}")
        L.ls_set_sync(self.h, sync_every)
        self.D, self.card_q, self.dtype = card_dim, card_q, dtype
        self.dropped_bytes = L.ls_dropped_bytes(self.h)
        self._meta_cache, self._tok_cache = {}, {}
        self.co_counts = {}                     # 与 TorchLibrary 同接口：共现计数（会话内；调用计数在 sal 字节里，随库持久）
        n = lambda: self.n
        # 元数据 (end_pos, source, sal, flags, level, ptr, nxt, n_tokens, rows)：sal 和 nxt 会被后来的写入改，每次现取
        self.tokens = _View(self._tokens, n)
        self.end_pos = _View(lambda j: self._m(j)[0], n)
        self.source = _View(lambda j: self._m(j)[1], n)
        self.sal = _View(lambda j: self._m(j, fresh=True)[2], n)
        self.level = _View(lambda j: self._m(j)[4], n)
        self.ptr = _View(lambda j: self._m(j)[5], n)
        self.nxt = _View(lambda j: self._m(j, fresh=True)[6], n)
        self.content = _View(self._content, n)

    @property
    def n(self):
        return int(self.L.ls_len(self.h))

    def _m(self, j, fresh=False):
        if not fresh and j in self._meta_cache:
            return self._meta_cache[j]
        c = ctypes
        e, s, sal, fl, lv, p, nx, nt, rows = c.c_uint64(), c.c_uint8(), c.c_uint8(), c.c_uint8(), c.c_uint8(), c.c_uint64(), c.c_uint64(), c.c_uint32(), c.c_uint32()
        r = self.L.ls_meta(self.h, j, *(c.byref(x) for x in (e, s, sal, fl, lv, p, nx, nt, rows)))
        if r < 0:
            raise IndexError(j)
        none = lambda v: -1 if v == self.NONE else int(v)
        out = (int(e.value), int(s.value), int(sal.value), int(fl.value), int(lv.value), none(p.value), none(nx.value), int(nt.value), int(rows.value))
        self._meta_cache[j] = out
        return out

    def _tokens(self, j):
        if j in self._tok_cache:
            return list(self._tok_cache[j])
        nt = self._m(j)[7]
        buf = np.zeros(max(nt, 1), dtype=np.uint16)
        if self.L.ls_tokens(self.h, j, buf.ctypes.data, nt) < 0:
            raise IndexError(j)
        out = buf[:nt].astype(np.int64).tolist()
        self._tok_cache[j] = out
        return list(out)

    def _content(self, j):
        rows, D = self._m(j)[8], self.D
        ints, exps = np.zeros((max(rows, 1), D), dtype=np.int8), np.zeros(max(rows, 1), dtype=np.int8)
        if self.L.ls_content(self.h, j, ints.ctypes.data, exps.ctypes.data, rows) < 0:
            raise IndexError(j)
        return torch.ldexp(torch.from_numpy(ints[:rows]).to(self.dtype), torch.from_numpy(exps[:rows].astype(np.int32))[:, None])

    def append(self, tokens, card, content, end_pos, source, sal=0, ptr=-1, level=0):
        t = np.asarray(tokens, dtype=np.uint16)
        c8 = np.round(card.detach().double().numpy() * self.card_q).clip(-127, 127).astype(np.int8)
        x = content.detach()
        e = row_exp(x)
        ints = np.ascontiguousarray(torch.ldexp(x, -e[:, None]).round().clamp(-127, 127).to(torch.int8).numpy())
        exps = np.ascontiguousarray(e.to(torch.int8).numpy())
        r = self.L.ls_append(self.h, t.ctypes.data, len(t), c8.ctypes.data, ints.ctypes.data, exps.ctypes.data, len(exps),
                             int(end_pos), source, sal, 0, level, self.NONE if ptr < 0 else ptr)
        if r < 0:
            raise RuntimeError(f"ls_append 失败 {r}")
        return int(r)

    def set_sal(self, i, byte):
        self.L.ls_set_salience(self.h, i, int(byte))

    def bump_calls(self, i):
        """与 TorchLibrary 同一字节分工：高 3 位重要度保留，低 5 位调用计数 +1（31 饱和）。"""
        sal = self.sal[i]
        self.set_sal(i, (sal & 0xE0) | min(31, (sal & 31) + 1))

    def detach(self):
        pass

    def sync(self):
        return self.L.ls_sync(self.h)

    def prefix_len(self, cut):
        return 0 if cut < 0 else int(self.L.ls_prefix_len(self.h, int(cut)))

    def meta(self, ids):
        """(end_pos, sal, level, ptr) 四个 LongTensor；ptr >= 0 = 派生条目（段/原型/想）。与 TorchLibrary 同接口。"""
        flat = ids.reshape(-1).tolist()
        m = [self._m(i, fresh=True) if i >= 0 else None for i in flat]
        e = torch.tensor([x[0] if x else 0 for x in m], dtype=torch.long)
        s = torch.tensor([x[2] if x else 0 for x in m], dtype=torch.long)
        lv = torch.tensor([x[4] if x else 0 for x in m], dtype=torch.long)
        p = torch.tensor([x[5] if x else 0 for x in m], dtype=torch.long)
        return e.view(ids.shape), s.view(ids.shape), lv.view(ids.shape), p.view(ids.shape)

    def candidates(self, q, cut, M):
        Nq = q.shape[0]
        q8 = np.ascontiguousarray(np.round(q.detach().double().numpy() * self.card_q).clip(-127, 127).astype(np.int8))
        cuts = np.ascontiguousarray(cut.numpy().astype(np.int64))
        ids, sc = np.zeros((Nq, M), dtype=np.int64), np.zeros((Nq, M), dtype=np.int32)
        if self.L.ls_search_batch(self.h, q8.ctypes.data, Nq, M, cuts.ctypes.data, ids.ctypes.data, sc.ctypes.data) < 0:
            raise RuntimeError("ls_search_batch 失败")
        return torch.from_numpy(ids), torch.from_numpy(sc / (self.card_q ** 2)).to(q.dtype)

    def cards(self, ids):
        flat = ids.reshape(-1).tolist()
        buf = np.zeros(self.D, dtype=np.int8)
        out = []
        for i in flat:
            if i < 0:
                out.append(torch.zeros(self.D, dtype=self.dtype))
                continue
            if self.L.ls_card(self.h, i, buf.ctypes.data) < 0:
                raise IndexError(i)
            out.append(torch.from_numpy(buf / self.card_q).to(self.dtype))
        return torch.stack(out).view(*ids.shape, self.D)

    def fetch(self, ids, p):
        out = []
        for j in ids:
            if j < 0:
                out.append(None)
                continue
            c, k = self._content(j), self._m(j, fresh=True)[6]
            if self._m(j)[4] == 0 and k >= 0 and self._m(k)[0] <= p - 1:
                c = torch.cat([c, self._content(k)])
            out.append(c)
        return out

    def close(self):
        if self.h:
            self.L.ls_close(self.h)
            self.h = None
