"""brain3/reasoning_tasks.py — 推理阶段的可验证题库生成器（owner 2026-10-22 11:45 批准）

推理阶段需要的是"能在有限拍内把答案算对/选对"的题，不是主观评分。这个模块生成
三类**可精确判分**的题，全部带程序可复核的结构化元数据：

* `arithmetic`：多步四则运算链（2–6 步），答案是唯一整数；
* `ordering`  ：n 个人的隐藏顺序 + 若干"排在…前面"约束，问顺序中的某一位，答案是唯一人名；
* `multihop`  ：2–3 跳实体关系链（"甲的儿子是乙；乙在杭州开出租车"），问关系链末端属性，
  答案在题面里逐字出现、可字面匹配。

设计约束（当前题库生成器范围；阶段合同见 `docs/BRAIN3_ARCHITECTURE.md` 与
`docs/UNIFIED_TRAINING_PLAN.md`）：

1. **不训练评判模型**：每道题的答案由本模块的 `verify_task` 独立重算，生成器与校验器
   不共用答案路径，避免"生成器写错、校验器跟着错"。
2. **每题带 `depth_hint`**：记录题目构造时的预计推理深度，供诊断和研究使用；它不是当前
   EOS-only 发声停止监督，也不会直接接管运行时的 stop 决策。
3. **确定性**：同一 `seed` 逐题可复现，`task_id` 由 family 与序号决定。
4. **不留歧义**：同一 hidden 结构的另一种问法也必须唯一解；生成期就重算验证。
5. 本模块只生成数据，不 import 训练侧模块，也不参与 loss 计算。

CLI（生成到磁盘）：

    python -m brain3.reasoning_tasks --out DIR --train 200000 --dev 2000 --confirmation 2000
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

FAMILIES: tuple[str, ...] = ("arithmetic", "ordering", "multihop")
SCHEMA = "brain3-reasoning-tasks-v1"

# 名字池刻意用日常中文名，避免与评测集/对话数据高度重合。
# 名字必须互不相同：抽样时重名会让排序题/关系链出现两个"同一个人"，答案不再唯一。
_NAMES = (
    "小周", "小吴", "小林", "小郑", "小陈", "小许", "小何", "小施", "小沈", "小韩",
    "小杨", "小朱", "小秦", "小尤", "小吕", "小张", "小王", "小李", "小赵", "小钱",
    "小孙", "小顾", "小侯", "小宋", "小袁", "小唐",
)
_RELATIONS = ("哥哥", "姐姐", "弟弟", "妹妹", "儿子", "女儿")
_PLACES = ("杭州", "合肥", "成都", "长沙", "郑州", "青岛", "厦门", "昆明", "大连", "苏州")
_JOBS = ("开出租车", "送快递", "做会计", "修空调", "开面馆", "当护士", "教小学", "看仓库")


@dataclass(frozen=True)
class Task:
    task_id: str
    family: str
    prompt: str
    answer: str
    depth_hint: int
    meta: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------- arithmetic


def _arith_task(index: int, rng: random.Random) -> Task:
    """多步运算链：从 n0 开始依次做 2–6 步，答案唯一。"""
    steps = rng.randint(2, 6)
    value = rng.randint(2, 40)
    lines = [f"从 {value} 开始"]
    operations: list[tuple[str, int]] = []
    for step in range(steps):
        # 只允许结果为正的减法；value 为 0/1 时不给减法，免得出现负数答案。
        kinds = ["add", "mul"] + (["sub"] if value >= 2 else [])
        kind = rng.choice(kinds)
        if kind == "add":
            amount = rng.randint(1, 30)
            value += amount
            operations.append(("add", amount))
            lines.append(f"加上 {amount}")
        elif kind == "sub":
            amount = rng.randint(1, value - 1)
            value -= amount
            operations.append(("sub", amount))
            lines.append(f"减去 {amount}")
        else:
            amount = rng.randint(2, 9)
            value *= amount
            operations.append(("mul", amount))
            lines.append(f"乘以 {amount}")
    prompt = "，".join(lines) + "，最后是多少？只写数字。"
    return Task(
        task_id=f"arith_{index:06d}", family="arithmetic", prompt=prompt,
        answer=str(value), depth_hint=steps,
        meta={"start": int(lines[0].split("从 ")[1].split(" 开始")[0]),
              "operations": operations},
    )


def _verify_arithmetic(task: Task) -> bool:
    """独立重算：只读 meta 里的起点与操作列表。"""
    value = task.meta["start"]
    for kind, amount in task.meta["operations"]:
        if kind == "add":
            value += amount
        elif kind == "sub":
            value -= amount
        elif kind == "mul":
            value *= amount
        else:  # pragma: no cover - generator never emits other kinds
            return False
        if value < 0:
            return False
    return task.answer == str(value) and len(task.meta["operations"]) == task.depth_hint


# ------------------------------------------------------------------ ordering


def _ordering_task(index: int, rng: random.Random) -> Task:
    """n 人的隐藏顺序 + 相邻约束；问其中一位，答案唯一。"""
    size = rng.randint(4, 6)
    names = rng.sample(_NAMES, size)
    order = list(names)
    rng.shuffle(order)
    pairs = [(order[i], order[i + 1]) for i in range(size - 1)]
    rng.shuffle(pairs)
    clues = "；".join(f"{left} 排在 {right} 前面" for left, right in pairs)
    question_kind = rng.choice(("position", "after"))
    if question_kind == "position":
        position = rng.randint(1, size)
        prompt = f"{size} 个人排队，{clues}。谁排第 {position} 个？只写名字。"
        answer = order[position - 1]
        meta = {"order": order, "pairs": pairs, "question": "position",
                "position": position}
    else:
        anchor = rng.randint(1, size - 1)
        prompt = f"{size} 个人排队，{clues}。排在 {order[anchor - 1]} 后面的是谁？只写名字。"
        answer = order[anchor]
        meta = {"order": order, "pairs": pairs, "question": "after",
                "anchor": anchor}
    depth_hint = size - 1
    return Task(task_id=f"ord_{index:06d}", family="ordering", prompt=prompt,
                answer=answer, depth_hint=depth_hint, meta=meta)


def _verify_ordering(task: Task) -> bool:
    """独立重算：从约束构造拓扑序，要求唯一，再读答案。"""
    pairs = [tuple(pair) for pair in task.meta["pairs"]]
    nodes = sorted({name for pair in pairs for name in pair})
    order = _unique_topological_order(nodes, pairs)
    if order is None:
        return False
    if task.meta["question"] == "position":
        return task.answer == order[task.meta["position"] - 1]
    if task.meta["question"] == "after":
        return task.answer == order[task.meta["anchor"]]
    return False


def _unique_topological_order(nodes: list[str], pairs: list[tuple[str, str]]) -> list[str] | None:
    """返回唯一拓扑序；有多个候选顺序时返回 None（题目不合格）。"""
    remaining = list(nodes)
    order: list[str] = []
    while remaining:
        heads = [name for name in remaining
                 if not any(right == name and left in remaining for left, right in pairs)]
        if len(heads) != 1:
            return None
        head = heads[0]
        order.append(head)
        remaining.remove(head)
    return order


# ------------------------------------------------------------------ multihop


def _multihop_task(index: int, rng: random.Random) -> Task:
    """2–3 跳关系链，问链末属性；答案在题面逐字出现。"""
    hops = rng.randint(2, 3)
    # hops 步推理对应 hops 个实体、hops-1 条关系，最后一步是末位实体的地点属性。
    chain = rng.sample(_NAMES, hops)
    # 关系只用于把相邻实体连起来（hops 个实体 -> hops-1 条关系），问句复用同一批关系。
    relations = [rng.choice(_RELATIONS) for _ in range(hops - 1)]
    place = rng.choice(_PLACES)
    job = rng.choice(_JOBS)
    facts: list[str] = []
    for hop in range(hops - 1):
        facts.append(f"{chain[hop]} 的{relations[hop]}是 {chain[hop + 1]}")
    facts.append(f"{chain[hops - 1]} 在{place}{job}")
    subject = chain[0]
    path = "".join(f"的{relations[hop]}" for hop in range(hops - 1))
    prompt = "；".join(facts) + f"。{subject}{path}在哪{job}？只写地名。"
    # 题干里至少出现过一次答案；仍由 verify 保证唯一。
    if place not in prompt:
        raise AssertionError("multihop answer must appear verbatim in the prompt")
    return Task(
        task_id=f"mh_{index:06d}", family="multihop", prompt=prompt, answer=place,
        depth_hint=hops,
        meta={"chain": chain, "relations": relations, "place": place, "job": job},
    )


def _verify_multihop(task: Task) -> bool:
    """独立重算：从链和关系走到底，取地点。"""
    chain = task.meta["chain"]
    relations = task.meta["relations"]
    if len(chain) != len(relations) + 1:
        return False
    if len(relations) != task.depth_hint - 1 or any(not relation for relation in relations):
        return False
    # 关系链必须与题面一致（每个"甲的关系是乙"都是链上的相邻对）。
    for hop, relation in enumerate(relations):
        fragment = f"{chain[hop]} 的{relation}是 {chain[hop + 1]}"
        if fragment not in task.prompt:
            return False
    if task.answer not in task.prompt:
        return False
    return task.answer == task.meta["place"]


# ---------------------------------------------------------------- public API

_BUILDERS = {
    "arithmetic": _arith_task,
    "ordering": _ordering_task,
    "multihop": _multihop_task,
}
_VERIFIERS = {
    "arithmetic": _verify_arithmetic,
    "ordering": _verify_ordering,
    "multihop": _verify_multihop,
}


def generate_task(family: str, index: int, seed: int) -> Task:
    """按 family + 序号生成一条题；同 seed 同 index 逐字复现。"""
    if family not in _BUILDERS:
        raise ValueError(f"unknown family: {family}")
    # 每个 (family, seed, index) 独立 RNG，避免"多生成一条就改变全部题目"。
    rng = random.Random(f"brain3-reasoning|{family}|{seed}|{index}")
    task = _BUILDERS[family](index, rng)
    if not verify_task(task):
        raise RuntimeError(f"generator produced an unverifiable task: {task}")
    return task


def generate_mix(count: int, seed: int, *, weights: dict[str, float] | None = None) -> list[Task]:
    """按权重混合生成 count 条题（默认算术 40% / 排序 30% / 多跳 30%）。"""
    weights = weights or {"arithmetic": 0.4, "ordering": 0.3, "multihop": 0.3}
    total = sum(weights.values())
    plan: list[str] = []
    for family, weight in weights.items():
        plan.extend([family] * int(round(count * weight / total)))
    while len(plan) < count:
        plan.append("arithmetic")
    rng = random.Random(f"brain3-reasoning-mix|{seed}|{count}")
    rng.shuffle(plan)
    per_family: dict[str, int] = {family: 0 for family in FAMILIES}
    tasks: list[Task] = []
    for family in plan[:count]:
        index = per_family[family]
        per_family[family] += 1
        tasks.append(generate_task(family, index, seed))
    return tasks


def verify_task(task: Task) -> bool:
    """每道题都必须能被独立重算校验；生成器与训练器都走这一道门。"""
    verifier = _VERIFIERS.get(task.family)
    if verifier is None:
        return False
    if not task.answer.strip():
        return False
    if any(char.isdigit() for char in task.answer) and task.family != "arithmetic":
        return False
    return verifier(task)


def write_tasks(path: Path, tasks: Iterable[Task]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("w", encoding="utf-8") as sink:
        for task in tasks:
            sink.write(json.dumps(task.as_dict(), ensure_ascii=False) + "\n")
            written += 1
    return written


def read_tasks(path: Path) -> list[Task]:
    tasks = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                tasks.append(Task(**json.loads(line)))
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--train", type=int, default=200_000)
    parser.add_argument("--dev", type=int, default=2_000)
    parser.add_argument("--confirmation", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()
    plan = (("train", args.train, args.seed),
            ("dev", args.dev, args.seed + 1),
            ("confirmation", args.confirmation, args.seed + 2))
    for split, count, seed in plan:
        tasks = generate_mix(count, seed)
        path = args.out / f"{split}.jsonl"
        written = write_tasks(path, tasks)
        depth = sorted(task.depth_hint for task in tasks)
        print(json.dumps({"split": split, "path": str(path), "tasks": written,
                          "depth_min": depth[0], "depth_max": depth[-1],
                          "depth_mean": round(sum(depth) / len(depth), 2)},
                         ensure_ascii=False))


if __name__ == "__main__":  # pragma: no cover
    main()
