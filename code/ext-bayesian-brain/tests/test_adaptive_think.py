"""A learned stop policy is a seam, not a behaviour change.

`adaptive_think` is still called by nothing, so its hand-set stopper is a
documented contract rather than a live path.  These tests pin the three things
that contract needs once a policy is plugged in: the default is untouched, a
policy stop can never be confused with a threshold stop or with a spent budget,
and a burst stays resumable from the same state whichever stopper ran.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from brain3.block_lm import PROGRESS_LOG_LIMIT, BlockLMConfig, Brain3BlockLM

LEGACY_KEYS = {"thought", "logits", "ticks_this_burst", "ticks_total",
               "stop_reason", "progress"}
TOKENS = torch.tensor([[3, 7, 9, 11, 4, 4, 12, 20, 5, 13]], dtype=torch.long)
# Far above any real progress value, so the plateau rule fires at the first
# legal tick; far below it (0.0), so the plateau rule never fires at all.
NEVER = 0.0
ALWAYS = 1e9


def tiny() -> Brain3BlockLM:
    torch.manual_seed(11)
    return Brain3BlockLM(BlockLMConfig(vocab_size=47, dim=8, conv_channels=12,
                                       dilations=(1, 2), ticks=2, n_anchors=4))


def thought(net=None):
    return tiny().begin_thought(TOKENS) if net is None else net.begin_thought(TOKENS)


def fixed(verdict, log=None):
    """A policy whose answer is `verdict`, recording what it was asked."""
    class _Fixed:
        def should_stop(self, thought, progress):
            if log is not None:
                log.append((int(thought.ticks_done), tuple(progress)))
            return verdict
    return _Fixed()


def watching(sink, verdict=False):
    """A policy that records the live state it was handed."""
    class _Watch:
        def should_stop(self, thought, progress):
            sink.append(thought.state.detach().clone())
            return verdict
    return _Watch()


def mimicks_threshold(stop_delta, plateau_ticks, log=None):
    """A policy that reproduces the hand-set rule from the progress sequence."""
    class _Mimic:
        def should_stop(self, thought, progress):
            run = 0
            for value in reversed(progress):
                if value <= stop_delta:
                    run += 1
                else:
                    break
            if log is not None:
                log.append((int(thought.ticks_done), tuple(progress)))
            return run >= plateau_ticks
    return _Mimic()


class Collector:
    """A policy that snapshots the continuity fields it is handed."""

    def __init__(self, sink):
        self.sink = sink

    def should_stop(self, thought, progress):
        self.sink.append({"ticks_done": int(thought.ticks_done),
                          "last_progress": progress[-1],
                          "state": thought.state.detach().clone(),
                          "history_mean": thought.history_mean.detach().clone()})
        return False


def reference_burst(net, thought, *, burst_ticks, min_ticks, stop_delta,
                    plateau_ticks):
    """The hand-set stopper as its docstring states it, written from scratch."""
    stable = 0
    reason = "burst_budget"
    start = thought.ticks_done
    for local_tick in range(int(burst_ticks)):
        net.thought_tick(thought)
        if stop_delta is None:
            continue
        mean_progress = float(thought.last_progress.detach().mean().item())
        stable = stable + 1 if mean_progress <= float(stop_delta) else 0
        if local_tick + 1 >= int(min_ticks) and stable >= int(plateau_ticks):
            reason = "stable"
            break
    return reason, thought.ticks_done - start, thought.ticks_done


# ---- the hand-set path is the contract, and it is pinned -----------------

def test_legacy_stopping_arithmetic_matches_the_documented_rule():
    net = tiny()
    for stop_delta, min_ticks, plateau_ticks in [(None, 1, 3), (ALWAYS, 1, 3),
                                                 (NEVER, 1, 3), (ALWAYS, 4, 2),
                                                 (ALWAYS, 1, 5)]:
        kwargs = dict(burst_ticks=8, min_ticks=min_ticks, stop_delta=stop_delta,
                      plateau_ticks=plateau_ticks)
        want_reason, want_this, want_total = reference_burst(
            net, net.begin_thought(TOKENS), **kwargs)
        got = net.adaptive_think(net.begin_thought(TOKENS), **kwargs)
        assert (got["stop_reason"], got["ticks_this_burst"], got["ticks_total"]) \
            == (want_reason, want_this, want_total), kwargs
    # The three reachable default outcomes are still all reachable.
    assert net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=8,
                              stop_delta=ALWAYS)["stop_reason"] == "stable"
    assert net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=8,
                              stop_delta=NEVER)["stop_reason"] == "burst_budget"
    off = net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=8,
                             stop_delta=None)
    assert off["stop_reason"] == "burst_budget" and off["ticks_this_burst"] == 8


def test_legacy_path_returns_exactly_the_six_legacy_keys():
    """The pin: no policy means the historical dict, keys and values alike."""
    net = tiny()
    for stop_delta in (ALWAYS, NEVER, None):
        result = net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=5,
                                    stop_delta=stop_delta)
        assert set(result) == LEGACY_KEYS, stop_delta
        assert result["stop_reason"] in {"stable", "burst_budget"}
        assert torch.equal(result["logits"], net.thought_logits(result["thought"]))
        assert torch.equal(result["progress"], result["thought"].last_progress)


def test_a_policy_that_mimics_the_threshold_agrees_tick_for_tick():
    net = tiny()
    endings = set()
    for stop_delta, plateau_ticks in [(ALWAYS, 3), (NEVER, 2), (ALWAYS, 1)]:
        kwargs = dict(burst_ticks=8, min_ticks=1, plateau_ticks=plateau_ticks)
        hand = net.adaptive_think(net.begin_thought(TOKENS),
                                  stop_delta=stop_delta, **kwargs)
        learned = net.adaptive_think(
            net.begin_thought(TOKENS), stop_delta=stop_delta,
            policy=mimicks_threshold(stop_delta, plateau_ticks), **kwargs)
        assert learned["ticks_this_burst"] == hand["ticks_this_burst"]
        assert learned["ticks_total"] == hand["ticks_total"]
        assert torch.equal(learned["thought"].state, hand["thought"].state)
        assert torch.equal(learned["thought"].history_mean,
                           hand["thought"].history_mean)
        assert torch.equal(learned["logits"], hand["logits"])
        # Same stopping point, different word for who decided it.
        reason = {"stable": "policy_stop", "burst_budget": "burst_budget"}
        assert learned["stop_reason"] == reason[hand["stop_reason"]]
        assert (hand["stop_reason"] == "stable") == \
            (learned["stop_reason"] == "policy_stop")
        endings.add(hand["stop_reason"])
    # The regimes really did exercise both endings, in both paths.
    assert endings == {"stable", "burst_budget"}


# ---- the three stop reasons stay apart ----------------------------------

def test_a_policy_stop_is_never_confused_with_stable_or_budget():
    net = tiny()
    stops = {
        "stable": net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=8,
                                     stop_delta=ALWAYS)["stop_reason"],
        "budget": net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=8,
                                     stop_delta=NEVER)["stop_reason"],
        "policy": net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=8,
                                     stop_delta=NEVER,
                                     policy=fixed(True))["stop_reason"],
    }
    assert stops == {"stable": "stable", "budget": "burst_budget",
                     "policy": "policy_stop"}
    # A policy replaces the stopper; it never reports the threshold's reason,
    # and a spent budget is still the only "call me again" signal.
    assert net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=8,
                              stop_delta=ALWAYS,
                              policy=fixed(False))["stop_reason"] == "burst_budget"
    learned = net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=8,
                                 policy=fixed(True))
    assert set(learned) == LEGACY_KEYS | {"policy_consults", "policy_progress",
                                          "policy_progress_dropped"}
    assert learned["policy_consults"] == 1 and len(learned["policy_progress"]) == 1
    assert learned["policy_progress_dropped"] == 0
    # `stop_delta=None` means "never stop early" on the hand-set path; with a
    # policy it must not silently disable the stopper as well.
    assert net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=8,
                              stop_delta=None,
                              policy=fixed(True))["stop_reason"] == "policy_stop"


def test_a_caller_can_tell_an_early_stop_from_a_late_one():
    """Both failure modes of a wrong policy leave evidence in the returned dict."""
    net = tiny()
    early = net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=12,
                               min_ticks=2, stop_delta=NEVER, policy=fixed(True))
    late = net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=12,
                              min_ticks=1, stop_delta=ALWAYS, policy=fixed(False))
    # Stopped at the floor while the state was still moving hard every tick.
    assert early["stop_reason"] == "policy_stop"
    assert early["ticks_this_burst"] == 2 and early["policy_consults"] == 1
    assert min(early["policy_progress"]) > NEVER
    # Kept ticking over a burst the hand-set rule would have ended at tick 1.
    assert late["stop_reason"] == "burst_budget"
    assert late["ticks_this_burst"] == 12 and late["policy_consults"] == 12
    assert max(late["policy_progress"]) <= ALWAYS


# ---- the floor and the evidence ------------------------------------------

def test_policy_is_never_consulted_before_min_ticks():
    log = []
    result = tiny().adaptive_think(thought(), burst_ticks=16, min_ticks=5,
                                   stop_delta=NEVER,
                                   policy=fixed(True, log=log))
    assert result["ticks_this_burst"] == 5
    assert result["stop_reason"] == "policy_stop"
    assert result["policy_consults"] == 1
    assert [seen[0] for seen in log] == [5]
    assert [len(seen[1]) for seen in log] == [5]


def test_policy_sees_the_live_state_and_one_continuous_evidence_chain():
    net = tiny()
    log = []
    live = net.begin_thought(TOKENS)
    first = net.adaptive_think(live, burst_ticks=3, stop_delta=NEVER,
                               policy=fixed(False, log=log))
    assert [len(seen[1]) for seen in log] == [1, 2, 3]
    assert all(isinstance(v, float) for v in first["policy_progress"])
    # The budget is per call; the evidence chain is not.  The resumed burst
    # opens where the previous one stopped.
    net.adaptive_think(live, burst_ticks=2, stop_delta=NEVER,
                       policy=fixed(False, log=log))
    assert [len(seen[1]) for seen in log[3:]] == [4, 5]
    assert [seen[0] for seen in log] == [1, 2, 3, 4, 5]
    # The resumed burst's first view opens with the previous burst's evidence,
    # unchanged and not re-derived.
    assert log[3][1][:3] == first["policy_progress"]
    states = []
    net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=4,
                       stop_delta=NEVER, policy=watching(states))
    assert states and not torch.equal(states[0], states[-1])


def test_policy_may_read_the_continuous_state_not_just_this_tick():
    """What the policy judges with is F's live state, history included."""
    seen = []

    class _Reader:
        def should_stop(self, thought, progress):
            seen.append((thought.state.detach().clone(),
                         thought.history_mean.detach().clone(),
                         thought.last_progress.detach().clone(),
                         int(thought.ticks_done), progress[-1]))
            return False

    net = tiny()
    live = net.begin_thought(TOKENS)
    net.adaptive_think(live, burst_ticks=4, stop_delta=NEVER, policy=_Reader())
    assert len(seen) == 4
    # It is one continuous stream: the state moves every tick and the history
    # summary keeps folding it in, instead of being re-derived per tick.
    assert not torch.equal(seen[0][0], seen[-1][0])
    assert not torch.equal(seen[0][1], seen[-1][1])
    assert [row[3] for row in seen] == [1, 2, 3, 4]
    assert all(row[4] == float(row[2].mean().item()) for row in seen)


def test_a_resumed_burst_shows_the_policy_the_same_continuing_stream():
    """What crosses the call boundary is the thought, not the bookkeeping."""
    net = tiny()
    seen = []
    live = net.begin_thought(TOKENS)
    born = live.history_mean.detach().clone()
    first = net.adaptive_think(live, burst_ticks=3, stop_delta=NEVER,
                               policy=fixed(False))
    after_first = live.history_mean.detach().clone()
    second = net.adaptive_think(live, burst_ticks=3, stop_delta=NEVER,
                                policy=Collector(seen))
    straight = net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=6,
                                  stop_delta=NEVER, policy=fixed(False))
    # The policy's clock keeps counting one thought, it does not restart at 1.
    assert [row["ticks_done"] for row in seen] == [4, 5, 6]
    assert first["ticks_total"] == 3 and second["ticks_total"] == 6
    # history_mean kept folding the stream in across the boundary instead of
    # being rebuilt from the carried state.
    assert not torch.equal(after_first, born)
    assert not torch.equal(seen[0]["history_mean"], after_first)
    assert not torch.equal(seen[0]["history_mean"], seen[-1]["history_mean"])
    # And the state it judges is bit-for-bit the state of an unbroken run.
    assert torch.equal(second["thought"].state, straight["thought"].state)
    assert torch.equal(seen[-1]["state"], straight["thought"].state)
    # The evidence chain is continuous: the second burst's view ends with the
    # whole six ticks, not just its own three.
    assert len(second["policy_progress"]) == 6
    assert second["policy_progress"][:3] == first["policy_progress"]
    assert second["policy_progress"] == straight["policy_progress"]
    assert first["policy_progress"][-1] == float(
        first["progress"].detach().mean().item())


def test_refresh_thought_context_carries_the_thought_forward():
    """The other continuation path must not drop the recurrent history."""
    net = tiny()
    live = net.begin_thought(TOKENS)
    ran = net.adaptive_think(live, burst_ticks=3, stop_delta=NEVER,
                             policy=fixed(False))
    fresh = net.refresh_thought_context(live, TOKENS)
    assert fresh.ticks_done == 3
    assert torch.equal(fresh.last_progress, live.last_progress)
    assert torch.equal(fresh.history_mean, live.history_mean)
    assert torch.equal(fresh.state, live.state)
    # New words are a new observation, not a new thought: the evidence chain
    # travels with the state.
    assert torch.equal(torch.stack(fresh.progress_log),
                       torch.stack(live.progress_log))
    assert fresh.progress_dropped == live.progress_dropped
    resumed = net.adaptive_think(fresh, burst_ticks=2, stop_delta=NEVER,
                                 policy=fixed(True))
    assert resumed["ticks_this_burst"] == 1
    assert resumed["ticks_total"] == ran["ticks_total"] + 1
    assert resumed["stop_reason"] == "policy_stop"


# ---- resumability survives the policy path -------------------------------

def test_two_bursts_accumulate_into_one_continuation():
    """burst+burst must equal one long burst, or the seam broke resumability."""
    net = tiny()
    resumed = net.begin_thought(TOKENS)
    first = net.adaptive_think(resumed, burst_ticks=6, stop_delta=NEVER,
                               policy=fixed(False))
    second = net.adaptive_think(resumed, burst_ticks=6, stop_delta=NEVER,
                                policy=fixed(False))
    once = net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=12,
                              stop_delta=NEVER, policy=fixed(False))
    assert [first["ticks_this_burst"], second["ticks_this_burst"]] == [6, 6]
    assert [first["ticks_total"], second["ticks_total"]] == [6, 12]
    assert [first["stop_reason"], second["stop_reason"]] == ["burst_budget"] * 2
    assert second["ticks_this_burst"] == second["policy_consults"] == 6
    # Continuation, not restart: identical state and logits as never having
    # returned to the caller at all.
    assert torch.equal(second["thought"].state, once["thought"].state)
    assert torch.equal(second["thought"].history_mean, once["thought"].history_mean)
    assert torch.equal(second["thought"].query, once["thought"].query)
    assert torch.equal(second["logits"], once["logits"])
    assert torch.equal(second["progress"], once["progress"])


def test_a_burst_stopped_by_the_policy_can_still_be_resumed():
    net = tiny()
    stops = iter([False, True, False, False, False])

    class _StopSecond:
        def should_stop(self, thought, progress):
            return next(stops)

    live = net.begin_thought(TOKENS)
    first = net.adaptive_think(live, burst_ticks=8, stop_delta=NEVER,
                               policy=_StopSecond())
    assert (first["ticks_this_burst"], first["stop_reason"]) == (2, "policy_stop")
    tail = net.adaptive_think(live, burst_ticks=3, stop_delta=NEVER,
                              policy=fixed(False))
    straight = net.adaptive_think(net.begin_thought(TOKENS), burst_ticks=5,
                                  stop_delta=NEVER, policy=fixed(False))
    assert (tail["ticks_total"], tail["stop_reason"]) == (5, "burst_budget")
    assert torch.equal(tail["thought"].state, straight["thought"].state)
    assert torch.equal(tail["logits"], straight["logits"])


# ---- the evidence chain crosses bursts, and says when it is bounded -------

def test_a_second_call_sees_the_evidence_the_first_one_earned():
    """The case the chain exists for: 6 ticks, spent, then 6 more."""
    net = tiny()
    live = net.begin_thought(TOKENS)
    first = net.adaptive_think(live, burst_ticks=6, stop_delta=NEVER,
                               policy=fixed(False))
    log = []
    second = net.adaptive_think(live, burst_ticks=6, stop_delta=NEVER,
                                policy=fixed(False, log=log))
    assert first["stop_reason"] == second["stop_reason"] == "burst_budget"
    # Every decision in the second call could see the first six, and they are
    # the very numbers the first call reported.
    assert [len(seen[1]) for seen in log] == [7, 8, 9, 10, 11, 12]
    assert all(seen[1][:6] == first["policy_progress"] for seen in log)
    assert second["policy_progress"][:6] == first["policy_progress"]
    assert len(second["policy_progress"]) == 12
    assert second["policy_progress_dropped"] == 0


def test_the_evidence_chain_is_bounded_and_what_it_lost_is_reported():
    net = tiny()
    live = net.begin_thought(TOKENS)
    log = []
    long_run = PROGRESS_LOG_LIMIT + 5
    result = net.adaptive_think(live, burst_ticks=long_run, stop_delta=NEVER,
                                policy=fixed(False, log=log))
    views = [seen[1] for seen in log]
    early, window = views[4], views[-1]
    assert len(early) == 5 and early[0] != early[1]
    assert len(window) == PROGRESS_LOG_LIMIT
    assert result["policy_progress_dropped"] == live.progress_dropped == 5
    # The cap holds at every single consult, never just at the end.
    assert [len(view) for view in views] == [
        min(tick, PROGRESS_LOG_LIMIT) for tick in range(1, long_run + 1)]
    # Oldest-first, stated as a fact about the numbers: the window opens at the
    # tick where the cap started biting, and the newest tick is never the one
    # that fell off.
    assert [window[i] for i in range(4)] == [views[5 + i][-1] for i in range(4)]
    assert window[0] != early[0]
    assert window[-1] == views[-1][-1]
    # Nothing is lost before the cap is reached.
    fresh = net.adaptive_think(net.begin_thought(TOKENS),
                               burst_ticks=PROGRESS_LOG_LIMIT, stop_delta=NEVER,
                               policy=fixed(False))
    assert len(fresh["policy_progress"]) == PROGRESS_LOG_LIMIT
    assert fresh["policy_progress_dropped"] == 0


def test_truncation_is_never_silent_for_a_policy_that_reads_the_counter():
    seen = []

    class _Counters:
        def should_stop(self, thought, progress):
            seen.append((len(progress), int(thought.progress_dropped)))
            return False

    net = tiny()
    result = net.adaptive_think(net.begin_thought(TOKENS),
                                burst_ticks=PROGRESS_LOG_LIMIT + 2,
                                stop_delta=NEVER, policy=_Counters())
    assert seen[0] == (1, 0)
    assert seen[-1] == (PROGRESS_LOG_LIMIT, 2)
    assert result["policy_progress_dropped"] == 2


# ---- a misbehaving policy fails loudly -----------------------------------

class PolicyBoom(RuntimeError):
    pass


@pytest.mark.parametrize("bad", [None, 0, 1, "stop", np.bool_(True),
                                 torch.tensor(True), object()])
def test_a_policy_returning_a_non_bool_raises(bad):
    with pytest.raises(TypeError, match="must return a bool"):
        tiny().adaptive_think(thought(), burst_ticks=4, policy=fixed(bad))


def test_a_policy_without_should_stop_raises_before_any_tick():
    class _NotAPolicy:
        stop = True

    live = thought()
    with pytest.raises(TypeError, match="ContinueStopPolicy.should_stop"):
        tiny().adaptive_think(live, burst_ticks=4, policy=_NotAPolicy())
    # Refused at the door: the thought was never ticked.
    assert live.ticks_done == 0


def test_an_exploding_policy_propagates_and_never_becomes_a_continue():
    class _Boom:
        def should_stop(self, thought, progress):
            raise PolicyBoom("classifier is not loaded")

    live = thought()
    with pytest.raises(PolicyBoom):
        tiny().adaptive_think(live, burst_ticks=8, policy=_Boom())
    # No rollback and no swallowed failure: the burst stays resumable from
    # exactly the tick the policy died on.
    assert live.ticks_done == 1
    after = tiny().adaptive_think(live, burst_ticks=2, stop_delta=NEVER,
                                  policy=fixed(False))
    assert after["ticks_total"] == 3 and after["stop_reason"] == "burst_budget"


def test_a_non_bool_after_real_ticks_still_raises_and_leaves_state_live():
    seen = []

    class _LateBad:
        def should_stop(self, thought, progress):
            seen.append(int(thought.ticks_done))
            return False if len(seen) == 1 else None

    net = tiny()
    live = net.begin_thought(TOKENS)
    with pytest.raises(TypeError, match="must return a bool"):
        net.adaptive_think(live, burst_ticks=8, min_ticks=1, policy=_LateBad())
    assert seen == [1, 2] and live.ticks_done == 2
    resumed = net.adaptive_think(live, burst_ticks=2, stop_delta=NEVER,
                                 policy=fixed(True))
    assert (resumed["ticks_total"], resumed["stop_reason"]) == (3, "policy_stop")
