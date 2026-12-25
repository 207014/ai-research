"""只读编译拓扑的**有界、按图身份+版本**缓存。

背景（T15/T18/T19 的续作，本轮唯一改动是缓存，不改任何计算语义）

`multi_output.forward_multi` 每次前向都要重建同一份拓扑派生结构：活动节点
按 `(layer, node_id)` 排序、每条边的权重解析、前馈有效边排序、每个目标的入边
按 `(source_node, edge_id)` 排序、输入/输出/读出节点筛选。在真实生产计算图上
（301 个活动节点、867 条活动边、latent 宽度 152）实测这一步约占单次前向的
30%–40%。这些派生结构是 **活动拓扑内容的纯函数**：只要活动节点/边的集合与内容
不变，重建结果逐位相同。

因此本轮引入一个**有界**缓存，键是“图对象身份 + 图版本”，值是编译出的拓扑。
缓存不改变任何计算、判定、审计或异常语义；它只让“同一张未变的图上反复前向”
不再重复做同一件纯函数工作。

为什么键必须是“身份 + 版本”，不能只用 revision

`DigitalNeuronGraph` 的 `revision` 只在同一对象内单调；`adopt_graph` / 回退 /
`from_snapshot` 会用**另一份对象**替换当前图，那份对象可能恰好拥有相同的
`revision`（例如回退到同版本快照）。若只按 `revision` 索引，就会把 A 图的编译
拓扑返回给 B 图——这正是“以 revision 跨图碰撞”。本缓存因此：

- 键含 `id(graph)`；
- 条目持有图的**强引用**，并以 `entry.graph is graph` 做身份比较，因此
  `id` 即使被 GC 复用也不会命中错误条目；
- 命中还要求 `entry.revision == graph.revision`。

于是“同一对象同版本”= 同一份活动拓扑；“换对象”或“换版本”= 必然未命中。

并发与一致读取（不新增锁，不改变锁序）

图是单写者的：`commit_mutation` 在副本上完成全部检查后，才一次性换成新字典并
递增 `revision`。本缓存在编译前后各读一次 `graph.revision`：

- 前后相同 → 认为读到的是一致快照，写入缓存；
- 前后不同（编译期间图被改写）→ **不写入**，丢弃本次结果并按新版本重编译；
- 连续多次不稳定 → 抛 :class:`TopologyCacheError`（失败闭合），绝不把一份
  自相矛盾的拓扑写进缓存或返回给调用方。

这不会引入新的锁，也不会与既有锁产生顺序倒置：整个机制只有 GIL 下的原子属性读，
没有获取任何新增锁。对“同线程前向 + 快照图前向”（生长闭环的实际路径）无关紧要；
对主线程只读与工作线程生长的并发场景，则是一次一致读取加固。

诚实边界：本机制不声称能重建历史拓扑，也不改变 `empty/None/异常` 语义。它只是
一个内存有界的纯函数结果缓存；缓存被清空或淘汰后重算，结果逐位不变。
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Callable, Generic, TypeVar


class TopologyCacheError(RuntimeError):
    """拓扑在编译期间持续变化，无法给出一致快照时失败闭合。"""


ResultT = TypeVar("ResultT")


class _Entry(Generic[ResultT]):
    __slots__ = ("graph", "revision", "value")

    def __init__(self, graph: Any, revision: int, value: ResultT) -> None:
        # 强引用：只要条目在缓存里，图对象就不会被 GC，`id(graph)` 也不会被复用。
        self.graph = graph
        self.revision = revision
        self.value = value


class GraphRevisionCache(Generic[ResultT]):
    """按 ``(id(graph), graph.revision)`` 索引的有界编译结果缓存。

    - **有界**：最多 ``max_entries`` 条，超限时按插入顺序淘汰最旧的一条
      （FIFO）。这是内存上限，不是学习容量，也不引入任何 LRU 语义。
    - **纯缓存**：淘汰/清空后重算必须得到逐位相同的结果（由调用方的编译函数
      保证，本类不做任何数值处理）。
    - **线程**：只使用普通 dict/OrderedDict 与整数计数；不做锁。命中判定是
      “身份 + 版本”，即使并发下重复编译也只是浪费一次纯函数计算，不会返回
      另一张图的结果。
    """

    def __init__(self, *, max_entries: int = 16, max_attempts: int = 8) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) \
                or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) \
                or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        self._entries: "OrderedDict[tuple[int, int], _Entry[ResultT]]" = OrderedDict()
        self._max_entries = max_entries
        self._max_attempts = max_attempts
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._unstable = 0

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def clear(self) -> None:
        """清空缓存与统计；不影响任何图或调用方状态。"""
        self._entries.clear()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._unstable = 0

    def get_or_compile(
        self, graph: Any, factory: Callable[[Any], ResultT]
    ) -> ResultT:
        """返回这张图当前版本对应的编译结果；未命中则用 ``factory`` 编译并缓存。

        ``factory(graph)`` 必须是**只读**的，并且只依赖活动拓扑内容。
        """
        for _ in range(self._max_attempts):
            revision = graph.revision
            key = (id(graph), revision)
            entry = self._entries.get(key)
            if entry is not None and entry.graph is graph \
                    and entry.revision == revision:
                self._hits += 1
                return entry.value
            self._misses += 1
            value = factory(graph)
            if graph.revision == revision:
                self._store(key, graph, revision, value)
                return value
            # 编译期间图被改写：本次结果可能跨了两个版本，丢弃并重试。
            self._unstable += 1
        raise TopologyCacheError(
            "graph revision kept changing during topology compile; refusing to "
            "cache or return an inconsistent topology")

    def _store(self, key: tuple[int, int], graph: Any, revision: int,
               value: ResultT) -> None:
        self._entries[key] = _Entry(graph, revision, value)
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
            self._evictions += 1

    def info(self) -> dict[str, int]:
        """只读统计：容量、当前条目数、命中/未命中/淘汰/不稳定重试次数。"""
        return {
            "max_entries": self._max_entries,
            "entries": len(self._entries),
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "unstable_retries": self._unstable,
        }


__all__ = ["GraphRevisionCache", "TopologyCacheError"]
