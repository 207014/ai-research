# 08-代码级设计：统一注意力替换 LibCross（第 1 块，精确到行）
> **状态（12-12 更正）**：本文写于 2026-12-01～12-04。04–24 号是现行自研架构 LifeModel 的设计，25–40 号是当时的学习算法研究，不是废弃历史；后续修正见 49/50 号与 00 号索引，结论是否仍成立以 49 号为准。

> **2026-11-30 更正（实现后）：本文 D1“A 层一个 SDPA 同时读 工作窗 ⊕ 记忆”撤回。**
> 原因是算出来的：并进一个 softmax 之后，每个 token 要和窗口里**所有**借回的行打分，S0 上约 2040 行，而它实际只需要自己这一段借的约 120 行，多算约 17 倍；
> 记忆这一段注意力 4.3 GFLOP/层，比该层其余部分加起来（3.5）还多。旧写法（每个借回的条目单独做注意力、加空 key、按检索权重加权融合，即 GCA，已核）
> 按段成批算只要 0.25。另外这个合并我是为了省下标机械而做的，没有证据；GCA 有原文证据，旧版也测到过较好的“读”。
> **保留的**：D2（条目内容就是存下的 h2，不重新编码）、D3、D4 的段语义、§5 的库接口；**换掉的**：§2 的统一 SWA 与 §3/§4 的 mask，改为按段成批、纯向量运算的 `MemRead`（`life/model/attn.py`）与 `LifeModel._plan`。
> 同时撤回部分 RoPE（`rope_frac`）：记忆不再与滑窗共用 softmax，不需要。


> 2026-11-30。这是**代码**，不是任务书：每一处改动给出**旧代码（带行号）→ 新代码**，可直接照抄实现。
> 基线：`life/` 当前 1255 行（`wc -l` 实测），`attn.py` 99 行 / `model.py` 389 行。
> 目标：删 `LibCross`（attn.py 52–99 行，48 行）与 `model.py` 里的 `_plan`/`_retrieve` 的分组下标机（约 70 行），
> 换成一个统一的注意力读取路径（净减约 90–110 行，`model/` 从 811 → ≤700）。

---

## 1. 设计决定（一句话一个，不留含糊）

**D1** 删除 `LibCross` 类、`model._plan`、`plan` 传递链。全部替换为：
A 层注意力直接拼 [工作窗 KV ⊕ 记忆激活 KV ⊕ 身份槽 KV] 为一条 KV，**一次 SDPA 读入**。

**D2** 记忆内容不再是"token 重过 1、2 层"（现状 `_plan` 第 351–354 行 `self.emb(tok)` + `self.blocks[l](h)`），
而是**直接存 h2 激活**（`[L, D]` 张量）。检索命中后经一个共享 `mem_norm + wK/wV` 投影成 K/V——**这一步就是"零传输"的落点：产生的 h2 = 消费的 h2，中间不重新编码。**

**D3** 查询/卡（钥匙）头不变：仍是 `pool(center(hn))` 投影（`model.py:122–126` 现有逻辑保留），
但库接口从"存 token+card、返回 id 由上层取 token 重编码"改为"存 key+h2、返回 h2"。见第 5 节。

**D4** 每个 token 生效的记忆集合 = 最近一个 ≤t 的查询句末所检索到的 k_ret 条（现有 `tok_buf` 语义，
`model.py:295` 的 `x <= t` 改逐字保留）。训练并行时用**块对角 mask** 实现同一语义（第 4 节）。

**D5** 身份槽从"LibCross 的 id_gate 门控加权"改为"拼进统一 KV 的两条固定条目"——删 `id_gate`，
身份不再需要门控：学出来的 `pk[0]`（身份位置嵌入）与注意力本身就能学着用/不用它（softmax 天然可压低）。

---

## 2. `attn.py`：新 `SWA`（统一注意力），逐行

**删**：`class LibCross` 全部（现 52–99 行）。
**改**：`SWA.forward` 加 `mem` 参数（`MemPlan` 或 None）；`__init__` 加 mem K/V 投影（**全局唯一一份，两个 A 层共享**——对应旧 `LibCross` 每 A 层一份的 3.3M 参数减为一份 1.6M）。

```python
class MemKV(nn.Module):
    """记忆激活 → K/V。全局一份，两个 A 层共享（旧 LibCross 是每层各一份 wq/wk/wv/wo+pq/pk，
    共 2×328960；这里一份 wK/wV/pk 共 2×65536+131×512≈20 万，省约 46 万参数）。"""
    def __init__(self, cfg):
        super().__init__()
        D, H = cfg.d, cfg.heads
        self.H = H
        self.norm = nn.RMSNorm(D)                       # 对应旧 LibCross.norm_kv
        self.wK = nn.Linear(D, D, bias=False)           # h2 → K
        self.wV = nn.Linear(D, D, bias=False)           # h2 → V
        n_pos = cfg.unit_cap + 2                         # 句内位置嵌入：第 1..L 个字（旧 n_pos=2*unit_cap+2 是“句+下一句”拼接；新库单句存储，+2 留余量）
        self.pk = nn.Embedding(n_pos, D)                 # 记忆条目内的位置（旧 LibCross.pk 的语义）
        nn.init.normal_(self.pk.weight, std=0.02)
        # wo 零初始化去掉：融合权重走 softmax 自然竞争，不需要输出投影
    def forward(self, h2_items):
        # h2_items: [NI, L, D]（已按条目 pad）；返回 K,V: [NI, L, H, dh]
        NI, L, _ = h2_items.shape
        h = self.norm(h2_items + self.pk(torch.arange(1, L + 1, device=h2_items.device))[None])
        return self.wK(h).view(NI, L, self.H, -1), self.wV(h).view(NI, L, self.H, -1)
```

```python
class SWA(nn.Module):
    def __init__(self, cfg):        # ← 原样保留 wq/wk/wv/wo/sink_k/sink_v（attn.py:22–29）
        ...
    def forward(self, x, pos, window, cache=None, mem=None):
        # mem: {"K": [B, NM, H, dh], "V": [B, NM, H, dh], "mask": [B, T, NM]（bool，
        #       token t 是否看见记忆条目 m——块对角，见第 4 节），或 None}
        # ↓ 1..3 行：q/k/v/RoPE/cache 拼接 全部原样（attn.py:31–41）
        ...
        # ↓ sink 拼接原样（attn.py:43–47）
        ...
        if mem is not None:                              # ★ 新增：记忆拼在同一条 KV 末尾
            K = torch.cat([K, mem["K"]], 1)              # [B, S_w+NM, H, dh]
            V = torch.cat([V, mem["V"]], 1)
            mem_mask = mem["mask"]                       # [B, T, NM]（sink 列已经在上面拼过 True，此处只拼 mem 列）
        else:
            mem_mask = torch.zeros(B, T, 0, dtype=torch.bool, device=x.device)
        mask = torch.cat([mask, mem_mask], 2)           # [B, T, ns+S_w+NM]
        o = F.scaled_dot_product_attention(q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2),
                                           attn_mask=mask[:, None])   # ← 原样，只是 KV 多了 mem 段
        return self.wo(o.transpose(1, 2).reshape(B, T, H * dh)), new_cache
```

**等价性论证（写给测试）**：mem=None 时新 SWA 与旧 SWA 逐位一致（KV 拼接长度 0，mask 列数 0）。
`tests/test_model.py::test_stepwise_equals_window` 不需要改——mem 路径下整段/逐步的等价由 mask 的构造保证
（mask 只依赖 `(t 的查询句末归属, m 的条目归属)`，与切块方式无关；`_retrieve` 在每个窗口内独立计算 mem，
`cur_buf` 接力携带跨窗口条目——语义与旧 `tok_buf` 相同）。

---

## 3. `model.py`：`_retrieve` 尾部重写（旧 261–301 行 + `_plan` 旧 341–370 行 → 新约 45 行）

**删**（旧代码，行号以当前 389 行版为准）：
- 262–268 行 `item_key/item_toks/add_item`（token 去重池）
- 270–295 行 `bufs/tok_buf` 构造（分组下标机）
- 341–370 行 `_plan` 整个（含 `self.emb(tok)`、`self.blocks[l](h)` **重编码**——零传输的缝就在这，删）
- `Block.forward` 里 `plan` 参数与 `self.cross(...)` 调用（旧 46–54 行改回纯 SWA 调用）

**新**（放进 `_retrieve` 末尾，接替旧 258–260 行产出）：

```python
        # ---- 组 mem：本窗口每个查询的记忆 K/V + 生效 mask（替代旧 bufs/tok_buf/_plan 三段）----
        # mem_kvs: 每条流 b 的 [k_ret(+carry), L, D] 激活张量列表；identity 同样是固定条目
        # 训练窗口内：q 时刻列表 qs_b=[e0,e1,...]；token t 生效集合 = 最近一个 ≤t 的查询的 k_ret 条 + 身份 2 条
        NI = 0
        entries = []          # (b, h2_item [L,D]) 顺序：先各 b 的 carry（上一窗口末条），再各查询的新检索，再身份
        # 1) carry：ctx.cur_buf[b]["items"] 现在直接存 h2 [L,D] 张量（旧版存 token 列表、下窗口重编码——删）
        # 2) 新检索：ch_ids 命中的 lib.h2[j]（[L,D]）
        # 3) 身份：ctx.identity[b] 的 token 经 emb+2 层算一次（身份条目数量固定 2 条/流，缓存进 ctx.identity_h）
        ...
        K, V = self.mem_kv(h2_items)                    # MemKV 全局共享（§2），[NI, L, H, dh]
        # 块对角 mask：mask[b, t, m] = (m 属于 token t 的生效集合)
        #   生效集合(t) = {最近 ≤t 的查询的 k_ret 条} ∪ {身份 2 条}   （carry 条目对所有 t 生效到第一个新查询）
        #   构造：arange 比较向量化——qs 时刻数组 Q[b] 升序，t 归属 q = searchsorted(Q[b], t, right)-1
        #   （纯张量运算，无 Python 逐 token 循环；B=1 运行时同理）
        mask = ...   # [B, T, NI_total]
        mem = {"K": K_expanded, "V": V_expanded, "mask": mask}
        return mem, info     # mem 直接传给 A 层（替代旧 plan），不再有 grp_idx/buf_items/item_h
```

**`_finish`（旧 372–389 行）**：`ctx.cur_buf[b] = {"items": [h2 张量列表], "w": ...}`——存 h2 而非 token。
其余（sal 写入、detach、pos 前进）原样。

---

## 4. mask 的精确构造（可测的规格，不是说明文字）

```python
# 输入：per-b 查询句末绝对下标 Q = [[q1, q2, ...], ...]（本窗口内，升序），
#       每查询的检索条目槽位 slots = [[ (start_m, count), ...], ...]（在 NI 轴上的段），
#       身份条目段 idm = (start, 2)，carry 段 cm = (start, k_ret)
# 对 t in 0..T-1（窗口内下标）：q_idx = searchsorted(Q[b], t, side="right") - 1
#   q_idx == -1 → 生效段 = carry 段 + 身份段
#   q_idx >= 0  → 生效段 = 该查询的 k_ret 段 + 身份段
# 向量化：
t = torch.arange(T)
qi = torch.searchsorted(Q_b, t, right=True) - 1        # [T]
sel = torch.where(qi >= 0, slot_start[qi.clamp(min=0)], carry_start)   # 段起点
m = torch.zeros(T, NI_total, dtype=torch.bool)
m.scatter_(1, sel[:, None] + torch.arange(k_ret)[None], True)         # k_ret 条
m[:, id_start:id_start + n_ident] = True                              # 身份恒可见
```

B 条流各自一行、堆成 `[B, T, NI_total]`。无 Python 逐 token 循环（§0.5 的批处理纪律）。
**carry 段 k_ret 条里，"没有借到"的槽位在 Lib 层面本来就是 `-1` 填充 → 其 h2 用零向量、mask 置 False
（对应旧版 `bi=-1` 的语义，逐条对应）。**

---

## 5. `lib.py`：接口从"返回 id"改为"返回激活"（零传输的另一半）

```python
class TorchLibrary:
    # append(tokens, key, h2, end_pos, source, sal, ptr) → int
    #   ↑ 旧版存 (tokens, card)；新版 card→key 同为 pool 投影（不变），
    #     新增 h2 [L,D]（内存持引用，detach 由调用方在窗口末统一做——与旧 pend 机制相同）
    # top(q, cut, M) → (idx [Nq,M], dots [Nq,M])          # 不变
    # fetch(idx) → h2 堆叠张量 [n, L, D]                    # ★ 新增：直接给激活，不返回 token
    #   Rust 版（run/rustlib.py）：fetch 从 mmap 段读取 fp16/int8 h2 回填原生 tensor（ABI：
    #   life_store_fetch(ptr, ids*, n, out_buf)，见 store/ABI.md 追加一节——返回后 Python 侧
    #   无再加工，直接进 MemKV 投影）
```

**h2 存储 dtype**：内存训练版 fp32/fp64（等价测试用）；Rust 版 int8 量化 h2（`_quant` 现有函数，STE 直通梯度
只在训练窗口内的 pend 条目上保留，`base` 段读回即反量化——与旧 card 的量化纪律一致，等价测试照旧逐位对照）。

---

## 6. `Block.forward` 与 `forward` 主干的精确改动

```python
# Block（旧 46–54 行）：
def forward(self, x, st, pos=None, window=None, mem=None):     # plan → mem
    if self.kind == "G":
        y, st = self.mix(self.n1(x), st); x = x + y
    else:
        y, st = self.mix(self.n1(x), pos, window, st); x = x + y
        x = x + self.mix_mem(self.n3(x), mem)   # ← 删：不再有独立 cross 分支；mem 已并入 self.mix 的 SDPA
    return x + self.ffn(self.n2(x)), st
# 实际落法：SWA.forward 直接吃 mem（§2），Block 只透传，n3 删掉
```

`forward` 主干（旧 186–192 行）：`plan` → `mem`，其余不动。
`tests/test_model.py::make()` 里对 `cross.wo/id_gate` 的随机初始化（24–27 行）改为对 `MemKV.wK/wV` 随机初始化
（否则零初始化路径读不到记忆——测试要"检索影响输出"的语义保持）。

---

## 7. 测试的精确改法（不是"加个测试"）

| 现有测试 | 改动 |
|---|---|
| `test_stepwise_equals_window` | 不改断言；mem 路径下自动覆盖（等价论证 §2 末尾） |
| `test_causality` | 不改 |
| `test_retrieval_is_outside_window` | 不改（cut 计算未动） |
| `test_grad_reaches_key_query_and_cross` | `cross.wo` → `MemKV.wK/wV`（断言梯度非零的对象换名） |
| `test_batch_streams_independent` | 不改 |
| **新增** `test_mem_is_h2_no_reencode` | 断言：`fetch(j)` 返回的张量与写入时 h2[j] 逐位一致（`torch.equal`）；且 A 层读到的 K/V 由该张量直接投影得到（hook 抓 MemKV 输入比对）——**这条就是"零传输"的可执行定义** |
| **新增** `test_mem_mask_blockdiag` | 手工构造 Q/slots，断言 mask 与 §4 规格逐元素一致 |

---

## 8. 行数核算（可复算）

| 项 | 旧 | 新 |
|---|---|---|
| attn.py LibCross | 48 | 0（MemKV 22 行） |
| model.py `_plan` | 30 | 0 |
| model.py bufs/tok_buf/add_item | 34 | 0（mem 组装 ~25 行 + mask ~14 行） |
| Block/`plan` 链 | ~6 | ~2 |
| **合计** | **118** | **~63** |

`model/` 811 → 约 756；再加 §5 lib.py 接口内联简化（teacher 路径不动）→ 目标 ≤700 在第 2 块（激活库落盘）完成后达成。

---

## 9. 顺序与验收（一条命令一条命令）

1. 先写 `MemKV` + 新 `SWA.forward(mem=)`（mem=None 旧路径逐位不变——`pytest tests/test_model.py::test_stepwise_equals_window` 直接过）。
2. 改 `_retrieve` 尾部产出 mem（旧 258–260 逻辑替换），`Block`/`forward` 透传。跑 `pytest tests/test_model.py tests/test_life.py`（13 项全过）。
3. 改 `lib.py` 接口 + `make()` 测试初始化 + 2 个新测试。跑全量 `python -m pytest`（18 项）+ `cd store && cargo test`（Rust 未动仍 10 项）。
4. 第 2 块（h2 落盘 mmap + Rust fetch ABI）另开一份 08b 设计，不在本块膨胀。