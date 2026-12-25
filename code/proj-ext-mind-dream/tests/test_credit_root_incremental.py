"""H3: incremental durable credit roots equal a cold full rescan (§4 mark&sweep).

Each retained lifecycle file is immutable once written, so its credit root marks
are computed once. Gates: the memoized union equals an independent cold-store
full rescan after (1) consecutive commits, (2) prune, (3) a failed prune that
leaves a residual snapshot, (4) reopening the store; a corrupt retained file
still fails closed after the memo is warm.
"""

import pathlib

import pytest

from mind_seed import BirthSpec, CoreConfig, GoalSpec, SeedCore, SeedRuntime, ToySignalOrgan
from mind_seed.checkpoint import CheckpointError, CheckpointStore
from mind_seed.credit import DEFAULT_CREDIT_STORE, collect_credit_cids


@pytest.fixture(autouse=True)
def _isolated_registry():
    DEFAULT_CREDIT_STORE._anchors.clear()
    DEFAULT_CREDIT_STORE._persisted.clear()
    DEFAULT_CREDIT_STORE._live_refs.clear()
    yield


def _life(path):
    core = SeedCore(CoreConfig(seed=3, initial_nodes=4, initial_edges=4))
    organ = ToySignalOrgan()
    runtime = SeedRuntime(core, organ, birth=BirthSpec.local(
        organ.describe(), core.config, budget=100000), checkpoint_dir=path,
        budget=100000, checkpoint_every=4)
    runtime.set_goal(GoalSpec.feedback(), authority="owner")
    return runtime


def _settle(runtime, label):
    record = runtime.tick()
    runtime.feedback(label, record["command_id"], 1.0, authority="owner", search=False)


def _full_rescan(path):
    cids = set()
    for view in CheckpointStore(path).retained_state_views():
        cids |= collect_credit_cids(view)
    return cids


class _Counting:
    def __init__(self):
        self.walks = 0

    def __call__(self, view):
        self.walks += 1
        return collect_credit_cids(view)


def test_incremental_roots_equal_full_rescan_over_consecutive_commits(tmp_path):
    """Input: 12 settled ticks (snapshot interval 4). Expected after each tick:
    the runtime's memo and an independent observer store both equal a cold full
    rescan (non-empty); the observer walks exactly the files newly retained since
    its previous call, and an immediate repeat walks 0. (The runtime's own store
    is already marked by its per-commit sweep, so it cannot count walks.)"""
    runtime = _life(tmp_path)
    store = runtime.checkpoints
    observer = CheckpointStore(tmp_path)
    collect = _Counting()
    seen = set()
    for i in range(12):
        _settle(runtime, "t.%d" % i)
        before = collect.walks
        roots = observer.retained_root_cids(collect)
        names = set(observer._retained_view_cache)
        assert collect.walks - before == len(names - seen)
        seen = names
        assert roots and roots == _full_rescan(tmp_path)
        assert store.retained_root_cids(collect_credit_cids) == roots
        repeat = collect.walks
        assert observer.retained_root_cids(collect) == roots
        assert collect.walks == repeat
    assert DEFAULT_CREDIT_STORE.durable_root_cids() >= store.retained_root_cids(collect_credit_cids)


def test_incremental_roots_equal_full_rescan_after_prune(tmp_path):
    """Input: 6 settled ticks, warm memo, then save_checkpoint (journal retire +
    snapshot prune). Expected: memo == cold rescan and every pruned file name
    has left the memo (its marks no longer root anything)."""
    runtime = _life(tmp_path)
    for i in range(6):
        _settle(runtime, "t.%d" % i)
    store = runtime.checkpoints
    store.retained_root_cids(collect_credit_cids)
    before = set(store._retained_view_cache)
    runtime.save_checkpoint()
    roots = store.retained_root_cids(collect_credit_cids)
    after = set(store._retained_view_cache)
    removed = before - after
    assert removed                     # the prune really retired files
    assert roots == _full_rescan(tmp_path)


def test_failed_prune_residual_snapshot_still_roots_its_objects(tmp_path, monkeypatch):
    """Input: a snapshot whose unlink fails during prune (left on disk).
    Expected: the residual stays in the memo, its own cids are a subset of the
    roots, and memo == cold rescan."""
    runtime = _life(tmp_path)
    for i in range(6):
        _settle(runtime, "t.%d" % i)
    store = runtime.checkpoints
    store.retained_root_cids(collect_credit_cids)
    _settle(runtime, "t.6")
    victims = {path.name for _, path in store._snapshot_candidates()}
    assert victims
    original = pathlib.Path.unlink

    def failing_unlink(self, missing_ok=False):
        if self.name in victims:
            raise PermissionError("simulated locked snapshot")
        return original(self, missing_ok=missing_ok)

    monkeypatch.setattr(pathlib.Path, "unlink", failing_unlink)
    runtime.save_checkpoint()
    monkeypatch.undo()
    current = {path.name for _, path in store._snapshot_candidates()}
    assert current - victims           # save wrote a differently-named head
    residual = current & victims
    assert residual                    # the failed prune left the old snapshot
    roots = store.retained_root_cids(collect_credit_cids)
    for name in residual:
        own = collect_credit_cids(CheckpointStore(tmp_path)._retained_entries()[name][1])
        assert own <= roots
    assert roots == _full_rescan(tmp_path)


def test_reopened_store_cold_memo_equals_warm_memo(tmp_path):
    """Input: 9 settled ticks, warm memo; then a brand-new CheckpointStore on the
    same directory (empty memo). Expected: identical root sets."""
    runtime = _life(tmp_path)
    for i in range(9):
        _settle(runtime, "t.%d" % i)
    warm = runtime.checkpoints.retained_root_cids(collect_credit_cids)
    cold = CheckpointStore(tmp_path).retained_root_cids(collect_credit_cids)
    assert warm and warm == cold


def test_corrupt_retained_file_fails_closed_after_warm_memo(tmp_path):
    """Input: warm memo, then one retained journal record replaced by garbage.
    Expected: the memo cannot mask it — enumeration raises CheckpointError and
    mark_and_sweep reports gc_error with zero disk deletions."""
    runtime = _life(tmp_path)
    for i in range(3):
        _settle(runtime, "t.%d" % i)
    store = runtime.checkpoints
    store.retained_root_cids(collect_credit_cids)
    journal = sorted(store.journal.glob("transaction_*.json"))
    assert journal
    journal[-1].write_text("{not json", encoding="utf-8")
    with pytest.raises(CheckpointError):
        store.retained_root_cids(collect_credit_cids)
    receipt = DEFAULT_CREDIT_STORE.mark_and_sweep(set())
    assert receipt["gc_error"]
    assert receipt["deleted_artifacts"] == []
