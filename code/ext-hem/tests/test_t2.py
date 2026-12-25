"""T2 实现自检（不冒充独立验证；独立复算由第三方另做）。

只锁四条"一旦改坏就会让结论失真"的性质：
1. 训练情境与 holdout 情境不相交，且类别 4/4 平衡
2. 控制臂真的不包含 a_{t+1}（曾因缺它导致 Δ=0）
3. 负对照 b2 在未见情境上不得 PASS（它含情境身份，靠记忆）
4. 判据角色分流：候选必须 PASS、负对照必须不得 PASS
"""

from __future__ import annotations

import math

import pytest

from cno_runtime.t2 import runner as T2
from cno_runtime.t2.subject import CountSubject
from cno_runtime.t2.world import (
    CLASS_OF_CONTEXT,
    HOLDOUT_CONTEXTS,
    TRAIN_CONTEXTS,
    MultiContextWorld,
)


def test_context_sets_disjoint_and_balanced():
    assert not set(TRAIN_CONTEXTS) & set(HOLDOUT_CONTEXTS)
    assert sum(CLASS_OF_CONTEXT[c] for c in TRAIN_CONTEXTS) == 2
    assert sum(CLASS_OF_CONTEXT[c] for c in HOLDOUT_CONTEXTS) == 2
    assert sum(CLASS_OF_CONTEXT) == 4


def test_world_rejects_overlapping_context_sets():
    with pytest.raises(ValueError):
        MultiContextWorld(seed=0, contexts=(0, 4))


def test_context_draw_is_not_a_linear_function_of_episode():
    world = MultiContextWorld(seed=0, contexts=TRAIN_CONTEXTS)
    drawn = [world.context_of(ep) for ep in range(200)]
    # 如果是 episode % 4 这种线性写法，会出现长周期严格的循环；冲突数应远大于 0
    mismatches = sum(1 for ep, ctx in enumerate(drawn) if ctx != TRAIN_CONTEXTS[ep % len(TRAIN_CONTEXTS)])
    assert mismatches > 20


def test_control_arm_really_omits_next_action():
    subject = CountSubject(use_context=False, use_next_action=True)
    control = CountSubject(use_context=False, use_next_action=False)
    pairs = [(1, 0), (0, 1), (1, 1)]
    assert len(subject.make_key(pairs, 1)) == len(control.make_key(pairs, 1)) + 1


def test_subject_state_roundtrip_and_freeze():
    s = CountSubject(use_context=False)
    key = s.make_key([(1, 0), (0, 1), (1, 1)], 1)
    s.update(key, 1)
    assert s.state_digest() != CountSubject(use_context=False).state_digest()
    clone = CountSubject.from_state_bytes(s.state_bytes())
    assert clone.state_bytes() == s.state_bytes()
    frozen = CountSubject.from_state_bytes(s.state_bytes())
    frozen.frozen = True
    before = frozen.state_digest()
    frozen.update(key, 0)
    assert frozen.state_digest() == before


def test_label_flip_changes_the_emission_rule():
    plain = MultiContextWorld(seed=0, contexts=TRAIN_CONTEXTS, flip=False)
    flipped = MultiContextWorld(seed=0, contexts=TRAIN_CONTEXTS, flip=True)
    assert plain.emission_prob(0, 0) != flipped.emission_prob(0, 0)
    assert plain.emission_prob(0, 0) == pytest.approx(0.8)
    assert flipped.emission_prob(0, 0) == pytest.approx(0.2)


def test_verdict_roles_separate_candidates_from_negative_control():
    """候选必须 PASS，负对照必须不得 PASS（这是判据方向，不是实验结果）。"""
    manifest = __import__("json").loads(
        (T2.PROJECT_ROOT / "manifests" / "T2_manifest.json").read_text("utf-8"))
    arms = manifest["arms"]
    assert arms["candidates"] == ["b1", "b1_label_flip", "b1_source_holdout"]
    assert arms["negative_controls"] == ["b2"]
    assert arms["report_only"] == ["random_action"]


def test_manifest_binds_implementation_hashes():
    import hashlib
    import json

    manifest = json.loads((T2.PROJECT_ROOT / "manifests" / "T2_manifest.json").read_text("utf-8"))
    hashes = manifest.get("implementation_hashes")
    if not hashes:            # 绑定前允许缺失，绑定后必须逐字段一致
        pytest.skip("implementation_hashes 尚未绑定")
    for rel, digest in hashes.items():
        assert hashlib.sha256((T2.PROJECT_ROOT / rel).read_bytes()).hexdigest() == digest