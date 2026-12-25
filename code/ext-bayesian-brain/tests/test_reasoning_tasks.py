"""推理题库生成器的测试：每条题都必须能被独立重算校验。

这些测试保护的是"可验证"本身——如果生成器悄悄产出无解/多解/答案与题面不一致的题，
推理阶段的准确率数字就失去意义。
"""
from __future__ import annotations

import json

import pytest

from brain3.reasoning_tasks import (FAMILIES, generate_mix, generate_task,
                                    read_tasks, verify_task, write_tasks)


def test_every_generated_task_passes_independent_verification():
    for family in FAMILIES:
        for index in range(200):
            task = generate_task(family, index, seed=7)
            assert verify_task(task), f"{family} #{index} failed verification"
            assert task.answer.strip()
            assert task.depth_hint >= 2


def test_same_seed_and_index_reproduce_the_exact_task():
    first = generate_task("multihop", 41, seed=99)
    second = generate_task("multihop", 41, seed=99)
    assert first == second
    other = generate_task("multihop", 41, seed=100)
    assert other.prompt != first.prompt or other.answer != first.answer


def test_mix_is_balanced_and_verifiable():
    tasks = generate_mix(300, seed=11)
    families = {task.family for task in tasks}
    assert families == set(FAMILIES)
    assert all(verify_task(task) for task in tasks)
    counts = {family: sum(1 for task in tasks if task.family == family)
              for family in FAMILIES}
    assert min(counts.values()) >= 60


def test_arithmetic_answer_is_recomputed_from_the_operation_list():
    for index in range(100):
        task = generate_task("arithmetic", index, seed=3)
        value = task.meta["start"]
        for kind, amount in task.meta["operations"]:
            value = {"add": value + amount, "sub": value - amount,
                     "mul": value * amount}[kind]
        assert task.answer == str(value)
        assert len(task.meta["operations"]) == task.depth_hint


def test_ordering_clues_determine_exactly_one_order():
    from brain3.reasoning_tasks import _unique_topological_order

    for index in range(100):
        task = generate_task("ordering", index, seed=5)
        pairs = [tuple(pair) for pair in task.meta["pairs"]]
        nodes = sorted({name for pair in pairs for name in pair})
        order = _unique_topological_order(nodes, pairs)
        assert order is not None, f"ordering #{index} is not uniquely determined"
        assert order == task.meta["order"] or task.answer in order


def test_multihop_answer_appears_verbatim_in_the_prompt():
    for index in range(100):
        task = generate_task("multihop", index, seed=13)
        assert task.answer in task.prompt
        assert len(task.meta["chain"]) == len(task.meta["relations"]) + 1


def test_multihop_verifier_rejects_a_corrupted_chain():
    from dataclasses import replace

    task = generate_task("multihop", 3, seed=21)
    broken = replace(task, prompt=task.prompt.replace(task.answer, "上海", 1))
    assert verify_task(broken) is False


def test_write_and_read_roundtrip(tmp_path):
    tasks = generate_mix(20, seed=17)
    path = tmp_path / "dev.jsonl"
    assert write_tasks(path, tasks) == 20
    loaded = read_tasks(path)
    def normalised(items):
        return json.loads(json.dumps([task.as_dict() for task in items]))
    assert normalised(loaded) == normalised(tasks)


def test_prompts_are_unique_in_a_large_sample():
    tasks = generate_mix(2000, seed=23)
    prompts = [task.prompt for task in tasks]
    assert len(set(prompts)) >= int(len(prompts) * 0.98)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
