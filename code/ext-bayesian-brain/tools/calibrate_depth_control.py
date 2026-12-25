"""Calibrate `DepthController`'s three hand-set thresholds on frozen held-out text.

`brain3/depth_control.py` asks one question -- *have I converged on my own
answer?* -- using three hand-set numbers: `certainty`, `logit_margin`,
`stable_steps`.  Its docstring has always said the thresholds "must be
calibrated against frozen per-depth heldout data before claiming an accuracy
benefit".  That data did not exist.  This tool produces it, on the one real
checkpoint, over the frozen clean-Chinese held-out set (`eval/chinese_clean`,
4 novels never entered training, 32 blocks x 4096 tokens), which is the only
instrument in this project that measures generalization rather than fit to the
training distribution.

What it measures.  For every (anchor, depth) pair it records the readout the
controller would see -- top-1 probability, top1-top2 logit margin, argmax
identity relative to the previous depth -- alongside the per-anchor cross
entropy of that same readout, which is the label `DepthController` does NOT get
to see.  Nothing else: no backward pass, no optimiser, no checkpoint write, and
the GPU is never touched (`--device cpu` is the only mode that runs a rollout;
CUDA is refused outright, because a training job owns the GPU on the box where
this is measured).

**Convergence is not benefit.**  The class answers "is my answer settled?", not
"would one more tick help?" -- the second question is unanswerable at inference,
because whether a tick helps is only knowable once the true next token exists.
The calibration objective is therefore NOT the accuracy of a stop decision;
there is no such accuracy available online.  It is:

    among policies that stop early, land the CE at the moment of stopping as
    close as possible to the best CE achievable at ANY depth on that same text,
    and stop as early as possible.

So this tool reports a trade-off curve, not a score: for each policy, the mean CE
at the stopping depth, the mean stopping depth, and the regret of stopping early
relative to the best depth the same anchor could have reached.  A policy that
stops early onto a much worse CE is a bad policy even though it "stopped
correctly", and a single recommended point is only ever printed together with
the cost of the alternatives around it.

Read-only with respect to the model.  Writes only the JSON/NPZ given by --output.

    python -B tools/calibrate_depth_control.py --device cpu --ticks 16
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.evaluate_chinese_clean import frozen_eval_inputs  # noqa: E402

DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "brain3.pt"
DEFAULT_TOKENIZER = ROOT / "tools" / "tokenizer_128k.json"
DEFAULT_OUT_DIR = ROOT / "eval" / "depth_control"
LADDER = (1, 2, 4, 8, 16)
SCHEMA = "brain3-depth-control-calibration/v1"

# The certainty grid deliberately reaches far below anything anyone would call
# "confident".  On this held-out set the top-1 probability of a 1000-perplexity
# readout sits in the low hundredths, so a grid floored at the hand-set 0.5
# would contain exactly one policy that ever stops early and could not map the
# trade-off at all.
CERTAINTY_GRID = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
                  0.9, 0.92, 0.95, 0.98, 0.99)
MARGIN_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
STABLE_GRID = (1, 2, 3)
BUDGET_GRID = (4, 8, 16)

# The triple this measurement produced.  `brain3/depth_control.py` carries it as
# the class defaults, and a test reads this module's output field to pin the two
# together -- so editing either one without re-measuring fails loudly instead of
# quietly leaving a hand-set number wearing a measured number's clothes.
CALIBRATED = (0.02, 0.5, 2)


def shipped_max_ticks() -> int:
    """The budget `DepthController` actually ships, read from the class.

    `max_ticks` is not one of the three thresholds under calibration, but the
    recommendation is chosen inside a budget, so reading it from the class is
    what keeps this tool from quietly calibrating against a budget nothing uses.
    """
    import inspect

    from brain3.depth_control import DepthController

    return int(inspect.signature(DepthController.__init__).parameters["max_ticks"].default)


# ---------------------------------------------------------------- collection


def measure(checkpoint_path, tokenizer_path, *, blocks, ticks, window_tokens,
            anchor_seed_step, threads):
    """One forward-only sweep: per (block, anchor, depth) CE + the three signals."""
    torch.set_num_threads(int(threads))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False,
                            mmap=True)
    step = int(checkpoint["global_step"])

    from brain3.block_lm import Brain3BlockLM, BlockLMConfig, multi_depth_reasoning_loss

    model = Brain3BlockLM(BlockLMConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    # The frozen-set integrity gate is the ruler's, not a second copy of it.
    opened = frozen_eval_inputs(tokenizer_path=tokenizer_path, checkpoint=checkpoint)
    frozen = opened["blocks"]
    del checkpoint["model"]

    n_blocks = min(int(blocks), len(frozen))
    ce_rows, prob_rows, margin_rows, argmax_rows = [], [], [], []
    block_index, anchor_index = [], []
    for index in range(n_blocks):
        ids = np.asarray(frozen[index], dtype=np.int64)[None]
        x = torch.from_numpy(ids)
        anchors = model.pick_anchor_windows(
            x.shape[1], int(anchor_seed_step) * (index + 1), window_tokens=window_tokens)
        started = time.perf_counter()
        with torch.no_grad():
            out = model.reasoning_logits(x, ticks=ticks, anchors=anchors,
                                         collect_depths=True)
            _, stats = multi_depth_reasoning_loss(out, x, record_stats=False,
                                                 collect_depth_ce=True)
        depth_ce = stats["depth_ce"].to(torch.float64).numpy()   # [n_depths, n_anchors]
        probs = np.empty_like(depth_ce)
        margins = np.empty_like(depth_ce)
        argmax = np.empty(depth_ce.shape, dtype=np.int64)
        for depth, lg in enumerate(out["depth_logits"]):
            row = lg[0].reshape(-1, lg.shape[-1]).double()
            best = torch.topk(row, k=2, dim=-1)
            logsum = torch.logsumexp(row, dim=-1)
            probs[depth] = np.exp(best.values[:, 0].numpy() - logsum.numpy())
            margins[depth] = (best.values[:, 0] - best.values[:, 1]).numpy()
            argmax[depth] = best.indices[:, 0].numpy()
        # Per block the readout table is [depths, anchors].  It is stored
        # anchor-major so the stacked table is [blocks, anchors, depths] and one
        # row is one anchor's whole trajectory over ticks.
        ce_rows.append(depth_ce.T)
        prob_rows.append(probs.T)
        margin_rows.append(margins.T)
        argmax_rows.append(argmax.T)
        block_index.append(np.full(depth_ce.shape[1], index, dtype=np.int64))
        anchor_index.append(np.asarray(anchors, dtype=np.int64))
        print(f"block {index + 1:02d}/{n_blocks} anchors={len(anchors)} "
              f"ce@d1={depth_ce[1].mean():.4f} ce@d{depth_ce.shape[0] - 1}="
              f"{depth_ce[-1].mean():.4f} {time.perf_counter() - started:.1f}s", flush=True)

    return {
        "checkpoint_step": step,
        "eval_blocks_sha256": opened["blocks_sha256"],
        "blocks": n_blocks,
        "anchors_per_block": int(block_index[0].size),
        "samples": int(sum(item.size for item in block_index)),
        "ticks": int(ticks),
        "window_tokens": int(window_tokens),
        "anchor_seed_step": int(anchor_seed_step),
        "ce": np.stack(ce_rows),
        "prob": np.stack(prob_rows),
        "margin": np.stack(margin_rows),
        "argmax": np.stack(argmax_rows),
        "block_index": np.concatenate(block_index),
        "anchor_position": np.concatenate(anchor_index),
    }


# ------------------------------------------------------------------- policy


def stable_counts(argmax):
    """Run length of an unchanged argmax along the depth axis, as DepthController counts it.

    `argmax` is [samples, depths]; the controller's first observation always
    yields stable == 1, and each later depth increments only if the argmax is
    identical to the previous depth's.
    """
    out = np.ones(argmax.shape, dtype=np.int64)
    same = argmax[:, 1:] == argmax[:, :-1]
    for depth in range(1, argmax.shape[1]):
        out[:, depth] = np.where(same[:, depth - 1], out[:, depth - 1] + 1, 1)
    return out


def simulate(data, *, certainty, logit_margin, stable_steps, max_ticks, min_ticks=1,
             reference=None):
    """Replay the class's own rule over the measured readout stream.

    Depth `t` of this stream is exactly tick `t` of `DepthController.observe`:
    the first observation is after one cognitive step.  The controller checks
    `tick >= max_ticks` first, so a policy that never converges within the
    budget stops at the budget and says so; that distinction is preserved.

    `reference` is the per-anchor best CE over the WHOLE measured depth range.
    It is deliberately supplied from outside rather than taken from this policy's
    own budget: if the yardstick moved with `max_ticks`, the cheapest way to
    score well would be to shrink the budget, which is a statement about the
    yardstick and not about the policy.
    """
    budget = int(max_ticks)
    if not 1 <= min_ticks <= budget:
        raise ValueError("min_ticks outside budget")
    if any(np.ndim(data[key]) != 2 for key in ("ce", "prob", "margin", "argmax")):
        raise ValueError("simulate() wants [samples, depths]; flatten "
                         "[blocks, anchors, depths] into rows first")
    depths = budget
    prob = data["prob"][:, 1:depths + 1]
    margin = data["margin"][:, 1:depths + 1]
    argmax = data["argmax"][:, 1:depths + 1]
    ce = data["ce"][:, 1:depths + 1]
    stable = stable_counts(argmax)
    high = (prob >= float(certainty)) & (margin >= float(logit_margin))
    converged = high & (stable >= int(stable_steps))
    converged[:, :max(0, int(min_ticks) - 1)] = False   # the min_ticks floor
    converged[:, -1] = False                             # tick == max_ticks is "budget"
    first = np.argmax(converged, axis=1)
    fired = converged.any(axis=1)
    stop_depth = np.where(fired, first + 1, depths)
    reason_budget = ~fired
    taken = np.arange(data["ce"].shape[0])
    ce_at_stop = ce[taken, stop_depth - 1]
    if reference is None:
        reference = data["ce"][:, 1:].min(axis=1)
    return {
        "certainty": float(certainty),
        "logit_margin": float(logit_margin),
        "stable_steps": int(stable_steps),
        "min_ticks": int(min_ticks),
        "max_ticks": budget,
        "mean_stop_depth": float(stop_depth.mean()),
        "mean_ce_at_stop": float(ce_at_stop.mean()),
        "mean_regret_vs_best_depth": float((ce_at_stop - reference).mean()),
        "ce_vs_full_budget": float(ce[:, -1].mean() - ce_at_stop.mean()),
        "stopped_at_depth_1": float(np.mean(stop_depth == 1)),
        "ran_out_of_budget": float(reason_budget.mean()),
        "reason_counts": {
            "confident_stable_readout": int((~reason_budget).sum()),
            "budget": int(reason_budget.sum()),
        },
        "_stop_depth": stop_depth,
        "_ce_at_stop": ce_at_stop,
    }


def signal_distribution(ce_matrix, flat, depth_axis):
    """What the three signals actually look like on this text, at every tick.

    A threshold can only be calibrated against the distribution it would be
    applied to.  This is the block that says whether a hand-set number is merely
    badly placed or simply unreachable: if the gate never opens, the stop
    decision never fires and the policy is "run to the budget", whatever the
    constants say.
    """
    prob = flat["prob"][:, 1:depth_axis]
    margin = flat["margin"][:, 1:depth_axis]
    quantiles = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
    per_tick = []
    for tick in range(1, depth_axis):
        column = prob[:, tick - 1]
        line = margin[:, tick - 1]
        per_tick.append({
            "ticks": tick,
            "prob_quantiles": {f"q{int(q * 100):02d}": float(np.quantile(column, q))
                               for q in quantiles},
            "margin_quantiles": {f"q{int(q * 100):02d}": float(np.quantile(line, q))
                                 for q in quantiles},
            "mean_ce": float(ce_matrix[:, tick].mean()),
        })
    stable = stable_counts(flat["argmax"][:, 1:depth_axis])
    return {
        "per_tick": per_tick,
        "top1_probability_over_all_ticks": {
            f"q{int(q * 100):02d}": float(np.quantile(prob, q)) for q in quantiles},
        "top1_top2_margin_over_all_ticks": {
            f"q{int(q * 100):02d}": float(np.quantile(margin, q)) for q in quantiles},
        "argmax_stability_over_all_ticks": {
            "mean_run_length": float(stable.mean()),
            "fraction_stable_2_or_more": float((stable >= 2).mean()),
        },
        "gate_reachability": {
            f"certainty_{c:g}": float((prob >= c).mean()) for c in CERTAINTY_GRID},
        "margin_reachability": {
            f"margin_{m:g}": float((margin >= m).mean()) for m in MARGIN_GRID},
        "hand_set_gate": {
            "certainty": 0.92, "logit_margin": 3.0, "stable_steps": 2,
            "fraction_of_ticks_where_both_signal_tests_pass": float(
                ((prob >= 0.92) & (margin >= 3.0)).mean()),
            "fraction_of_ticks_where_certainty_alone_passes": float((prob >= 0.92).mean()),
            "fraction_of_ticks_where_margin_alone_passes": float((margin >= 3.0).mean()),
            "note": ("a threshold whose gate opens on this fraction of ticks is not a "
                     "threshold; it is a constant the controller can never satisfy, and "
                     "the policy degenerates into always running to max_ticks"),
        },
    }


def pareto_front(rows):
    """Policies not beaten on BOTH axes: earlier stop and lower CE at stop."""
    front = []
    for row in rows:
        dominated = any(
            (other["mean_stop_depth"] <= row["mean_stop_depth"]
             and other["mean_ce_at_stop"] <= row["mean_ce_at_stop"])
            and (other["mean_stop_depth"] < row["mean_stop_depth"]
                 or other["mean_ce_at_stop"] < row["mean_ce_at_stop"])
            for other in rows)
        if not dominated:
            front.append(row)
    return sorted(front, key=lambda item: item["mean_stop_depth"])


def bootstrap_delta(data, first, second, *, resamples=2000, seed=20261018):
    """Block-level CI for mean CE at stop, `first` minus `second`.

    Anchors inside one 4096-token block share a prefix, a context memory and a
    retrieval bank, so they are not independent draws.  Blocks are.
    """
    block_of = data["block_index"]
    blocks = np.unique(block_of)
    per_block = []
    for block in blocks:
        rows = block_of == block
        per_block.append((first["_ce_at_stop"][rows].mean(),
                          second["_ce_at_stop"][rows].mean()))
    per_block = np.asarray(per_block, dtype=np.float64)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, per_block.shape[0], size=(resamples, per_block.shape[0]))
    deltas = per_block[picks, 0].mean(axis=1) - per_block[picks, 1].mean(axis=1)
    point = float(per_block[:, 0].mean() - per_block[:, 1].mean())
    return {"delta_nats": point,
            "ci95_low": float(np.quantile(deltas, 0.025)),
            "ci95_high": float(np.quantile(deltas, 0.975)),
            "blocks": int(per_block.shape[0])}


def public(row):
    return {key: value for key, value in row.items() if not key.startswith("_")}


# -------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--device", default="cpu", choices=("cpu",),
                        help="CPU only. The GPU on the measurement box belongs to a "
                             "running training job and this tool must not touch it.")
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--ticks", type=int, default=max(BUDGET_GRID),
                        help="deepest rollout; must cover the 16-tick readout")
    parser.add_argument("--window-tokens", type=int, default=4)
    parser.add_argument("--anchor-seed-step", type=int, default=37,
                        help="the same deterministic anchor jitter the reasoning probes use")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--measured-at", default=None)
    args = parser.parse_args()

    started = time.perf_counter()
    data = measure(Path(args.checkpoint), Path(args.tokenizer), blocks=args.blocks,
                   ticks=args.ticks, window_tokens=args.window_tokens,
                   anchor_seed_step=args.anchor_seed_step, threads=args.threads)
    depth_axis = data["ce"].shape[-1]
    if depth_axis - 1 < max(BUDGET_GRID):
        raise SystemExit(f"need at least {max(BUDGET_GRID)} ticks to measure a 16-tick "
                         f"readout; --ticks {args.ticks} gives {depth_axis - 1}")

    # One row per (block, anchor) trajectory; the depth axis is the tick axis the
    # controller walks.  Anchors inside a block stay identifiable through
    # `block_index`, which is the unit the bootstrap resamples.
    flat = {key: data[key].reshape(-1, depth_axis)
            for key in ("ce", "prob", "margin", "argmax")}
    flat["block_index"] = data["block_index"]
    ce_matrix = flat["ce"]

    # ---- the depth-vs-CE curve on the clean held-out set -------------------
    per_depth = []
    for depth in range(depth_axis):
        column = ce_matrix[:, depth]
        per_depth.append({
            "ticks": depth,
            "ce": float(column.mean()),
            "ppl": float(math.exp(column.mean())),
            "ce_at_1_tick": float(ce_matrix[:, 1].mean()),
            "delta_ce_vs_1_tick": float(column.mean() - ce_matrix[:, 1].mean()),
        })
    ladder = {str(t): {"ce": float(ce_matrix[:, t].mean()),
                       "ppl": float(math.exp(ce_matrix[:, t].mean())),
                       "delta_ce_vs_1_tick": float(ce_matrix[:, t].mean()
                                                   - ce_matrix[:, 1].mean())}
              for t in LADDER if t < depth_axis}
    best_ticks = int(ce_matrix.mean(axis=0).argmin())
    ladder_best = min((t for t in LADDER if t < depth_axis),
                      key=lambda t: ce_matrix[:, t].mean())
    cliff_ticks = max((t for t in LADDER if t < depth_axis),
                      key=lambda t: ce_matrix[:, t].mean())

    # ---- the stop-policy trade-off ----------------------------------------
    # One yardstick for every policy: the best CE each anchor reaches at ANY
    # measured depth.  A policy is scored on how close it lands to that, and on
    # how early it got there -- never on where its own budget happened to end.
    reference = ce_matrix[:, 1:].min(axis=1)
    reference_depth = ce_matrix[:, 1:].argmin(axis=1) + 1

    def run(**kwargs):
        return simulate(flat, reference=reference, **kwargs)

    grid = []
    for budget in BUDGET_GRID:
        if budget > depth_axis - 1:
            continue
        for certainty in CERTAINTY_GRID:
            for logit_margin in MARGIN_GRID:
                for stable_steps in STABLE_GRID:
                    grid.append(run(certainty=certainty, logit_margin=logit_margin,
                                    stable_steps=stable_steps, max_ticks=budget))

    # `max_ticks` is a budget, not one of the three thresholds under calibration,
    # and the class already ships a default for it.  The recommendation is
    # therefore chosen inside the default budget; the other budgets are reported
    # as sensitivity, not silently folded into the search.
    default_budget = shipped_max_ticks()
    at_default = [row for row in grid if row["max_ticks"] == default_budget]
    if not at_default:
        raise SystemExit(f"the grid has no policy at the class default budget {default_budget}")

    # The objective, applied lexicographically: lowest regret against the best
    # depth each anchor could have reached, earliest stop breaking the tie.
    recommended = min(at_default, key=lambda row: (row["mean_regret_vs_best_depth"],
                                                    row["mean_stop_depth"]))
    # The alternatives the owner is actually choosing between, each with its cost.
    # Reported in BANDS, not as "best subject to an upper cap": a single global
    # optimum that happens to stop at depth 1 is eligible under every cap, so a
    # cap table would print the same row eight times and show no trade-off at all.
    bands = ((0.0, 1.25), (1.25, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 6.0),
             (6.0, float(default_budget)))
    levels = []
    for low, high in bands:
        eligible = [row for row in at_default
                    if low < row["mean_stop_depth"] <= high + 1e-9]
        if not eligible:
            continue
        best = min(eligible, key=lambda row: (row["mean_regret_vs_best_depth"],
                                              row["mean_stop_depth"]))
        levels.append({"mean_stop_depth_band": [low, high], **public(best)})

    never = 10 ** 9
    one_tick = run(certainty=1.01, logit_margin=float("inf"),
                   stable_steps=never, max_ticks=1)
    full = {budget: run(certainty=1.01, logit_margin=float("inf"),
                        stable_steps=never, max_ticks=budget)
            for budget in BUDGET_GRID if budget <= depth_axis - 1}
    current = {budget: run(certainty=0.92, logit_margin=3.0, stable_steps=2,
                           max_ticks=budget)
               for budget in BUDGET_GRID if budget <= depth_axis - 1}
    calibrated = run(certainty=CALIBRATED[0], logit_margin=CALIBRATED[1],
                     stable_steps=CALIBRATED[2], max_ticks=default_budget)
    sweep_best = min(at_default, key=lambda row: (row["mean_regret_vs_best_depth"],
                                                  row["mean_stop_depth"]))

    result = {
        "schema": SCHEMA,
        "measured_at": args.measured_at or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": data["checkpoint_step"],
        "device": "cpu",
        "text": "eval/chinese_clean (4 novels, never trained on)",
        "eval_blocks_sha256": data["eval_blocks_sha256"],
        "blocks": data["blocks"],
        "anchors_per_block": data["anchors_per_block"],
        "samples": data["samples"],
        "ticks_measured": depth_axis - 1,
        "window_tokens": data["window_tokens"],
        "anchor_seed_step": data["anchor_seed_step"],
        "depth_ce_curve": per_depth,
        "ladder": ladder,
        "benefit_peak": {"all_depths": {"ticks": best_ticks,
                                        "ce": float(ce_matrix.mean(axis=0)[best_ticks]),
                                        "ppl": float(math.exp(ce_matrix.mean(axis=0)[best_ticks]))},
                         "ladder": {"ticks": ladder_best,
                                    "ce": float(ce_matrix[:, ladder_best].mean()),
                                    "ppl": float(math.exp(ce_matrix[:, ladder_best].mean()))}},
        "cliff": {"ladder": {"ticks": cliff_ticks,
                             "ce": float(ce_matrix[:, cliff_ticks].mean()),
                             "ppl": float(math.exp(ce_matrix[:, cliff_ticks].mean())),
                             "delta_ce_vs_1_tick": float(ce_matrix[:, cliff_ticks].mean()
                                                         - ce_matrix[:, 1].mean())}},
        "note_ce_scale": (
            "These are per-anchor cross entropies at the 32 reasoning anchors per block, "
            "not the ruler's all-position 0-tick CE over 4095 targets per block. They are "
            "comparable to each other across depths (same anchors, same text) and must not "
            "be compared against eval/chinese_clean/latest.json's ce field."),
        "signals": signal_distribution(ce_matrix, flat, depth_axis),
        "stop_policy_tradeoff": {
            "grid_size": len(grid),
            "certainty_grid": list(CERTAINTY_GRID),
            "logit_margin_grid": list(MARGIN_GRID),
            "stable_steps_grid": list(STABLE_GRID),
            "max_ticks_grid": [b for b in BUDGET_GRID if b <= depth_axis - 1],
            "objective": ("minimise mean CE-at-stop regret against the best CE any measured "
                          "depth reached on the same anchor, earliest stop breaking ties; "
                          f"the search is restricted to the class default budget "
                          f"max_ticks={default_budget} because max_ticks is a budget and not "
                          "one of the three thresholds under calibration"),
            "regret_reference": {
                "definition": ("per-anchor min CE over depths 1..%d, the same yardstick for "
                               "every policy" % (depth_axis - 1)),
                "mean_ce": float(reference.mean()),
                "mean_best_depth": float(reference_depth.mean()),
                "best_depth_histogram": {
                    str(t): int((reference_depth == t).sum())
                    for t in sorted(set(reference_depth.tolist()))},
            },
            "recommended": public(recommended),
            "recommended_rule": ("the lexicographic argmin of "
                                 "(mean_regret_vs_best_depth, mean_stop_depth) over the grid "
                                 f"at max_ticks={default_budget}"),
            "calibrated_defaults": {
                "certainty": CALIBRATED[0], "logit_margin": CALIBRATED[1],
                "stable_steps": CALIBRATED[2], "max_ticks": default_budget,
                "why_not_the_sweep_optimum": (
                    "the sweep optimum drives certainty and logit_margin to near-inert "
                    "values; the shipped triple keeps all three signals binding on real "
                    "fractions of the measured distributions, and pays for that with the "
                    "regret difference recorded below"),
                "metrics": public(calibrated),
                "measured_at_step": data["checkpoint_step"],
            },
            "sweep_optimum": public(sweep_best),
            "operating_points_by_stop_depth": levels,
            "pareto_front": [public(row) for row in pareto_front(at_default)],
            "budget_sensitivity": {
                str(budget): public(min(
                    [row for row in grid if row["max_ticks"] == budget],
                    key=lambda row: (row["mean_regret_vs_best_depth"],
                                     row["mean_stop_depth"])))
                for budget in BUDGET_GRID if budget <= depth_axis - 1},
            "baselines": {
                "always_stop_at_1_tick": public(one_tick),
                "never_stop_run_to_budget": {str(k): public(v) for k, v in full.items()},
                "hand_set_defaults_0.92_3.0_2": {str(k): public(v)
                                                  for k, v in current.items()},
            },
            "unreachable_oracle_best_depth": {
                "mean_ce": float(reference.mean()),
                "note": ("per-anchor argmin over depths, chosen with the true next token "
                         "in hand. It is the reference the regret is measured against, "
                         "not a policy anything could ship."),
            },
        },
        "bootstrap_ci_on_mean_ce_at_stop": {
            "calibrated_minus_hand_set": bootstrap_delta(
                flat, calibrated, current[default_budget]),
            "calibrated_minus_always_1_tick": bootstrap_delta(flat, calibrated, one_tick),
            "calibrated_minus_never_stop": bootstrap_delta(
                flat, calibrated, full[default_budget]),
            "calibrated_minus_sweep_optimum": bootstrap_delta(flat, sweep_best, calibrated),
            "hand_set_minus_never_stop": bootstrap_delta(
                flat, current[default_budget], full[default_budget]),
            "sweep_optimum_minus_always_1_tick": bootstrap_delta(
                flat, sweep_best, one_tick),
        },
        "total_seconds": round(time.perf_counter() - started, 1),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"calibration_step{data['checkpoint_step']}"
    json_path = out_dir / f"{tag}.json"
    npz_path = out_dir / f"{tag}_readouts.npz"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    np.savez_compressed(
        npz_path,
        ce=data["ce"], prob=data["prob"], margin=data["margin"], argmax=data["argmax"],
        block_index=data["block_index"], anchor_position=data["anchor_position"])

    print()
    print(f"-- depth vs CE on {result['text']} "
          f"(step {result['checkpoint_step']}, {result['samples']} anchors) --")
    for item in per_depth:
        mark = "  <- ladder peak" if item["ticks"] == ladder_best else ""
        print(f"  {item['ticks']:2d} ticks  ce {item['ce']:.4f}  ppl {item['ppl']:8.2f}"
              f"  vs 1-tick {item['delta_ce_vs_1_tick']:+.4f}{mark}")
    print()
    trade = result["stop_policy_tradeoff"]
    deepest = max(BUDGET_GRID)
    print(f"-- stop-policy trade-off, budget {default_budget} ticks "
          f"(regret vs best CE at any depth, mean {reference.mean():.4f}) --")
    print(f"  {'stop@':>6} {'ce@stop':>9} {'regret':>8} {'d vs 1tk':>9} {'budget%':>8}  policy")
    for label, row in (("always stop at 1 tick", one_tick),
                       ("never stop, 16 ticks", full[deepest]),
                       ("hand-set 0.92/3.0/2", current[default_budget]),
                       ("sweep optimum", sweep_best),
                       (f"SHIPPED DEFAULTS {CALIBRATED[0]:g}/{CALIBRATED[1]:g}/{CALIBRATED[2]}",
                        calibrated)):
        print(f"  {row['mean_stop_depth']:>6.2f} {row['mean_ce_at_stop']:>9.4f}"
              f" {row['mean_regret_vs_best_depth']:>8.4f}"
              f" {row['mean_ce_at_stop'] - one_tick['mean_ce_at_stop']:>9.4f}"
              f" {row['ran_out_of_budget']:>8.1%}  {label}"
              + (f"  c={row['certainty']} m={row['logit_margin']} s={row['stable_steps']}"
                if row is calibrated else ""))
    print()
    print("-- the alternatives: best policy in each stop-depth band, with its cost --")
    for row in trade["operating_points_by_stop_depth"]:
        low, high = row["mean_stop_depth_band"]
        print(f"  stop@({low:g},{high:g}] -> stop@{row['mean_stop_depth']:.2f}"
              f"  ce {row['mean_ce_at_stop']:.4f}"
              f"  regret {row['mean_regret_vs_best_depth']:.4f}"
              f"  vs 1-tick {row['mean_ce_at_stop'] - one_tick['mean_ce_at_stop']:+.4f}"
              f"  budget {row['ran_out_of_budget']:.1%}"
              f"  c={row['certainty']} m={row['logit_margin']} s={row['stable_steps']}")
    print()
    print("-- pareto front (stop depth vs CE at stop), budget "
          f"{default_budget} --")
    for row in trade["pareto_front"][:12]:
        print(f"  stop@{row['mean_stop_depth']:.2f}  ce {row['mean_ce_at_stop']:.4f}"
              f"  c={row['certainty']} m={row['logit_margin']} s={row['stable_steps']}")
    print()
    print("-- the three signals on this text --")
    gate = result["signals"]["hand_set_gate"]
    print(f"  top-1 probability  q50 {result['signals']['top1_probability_over_all_ticks']['q50']:.4f}"
          f"  q90 {result['signals']['top1_probability_over_all_ticks']['q75']:.4f}"
          f"  q99 {result['signals']['top1_probability_over_all_ticks']['q99']:.4f}")
    print(f"  top1-top2 margin   q50 {result['signals']['top1_top2_margin_over_all_ticks']['q50']:.3f}"
          f"  q75 {result['signals']['top1_top2_margin_over_all_ticks']['q75']:.3f}"
          f"  q99 {result['signals']['top1_top2_margin_over_all_ticks']['q99']:.3f}")
    print(f"  argmax unchanged since the previous tick: "
          f"{result['signals']['argmax_stability_over_all_ticks']['fraction_stable_2_or_more']:.1%}"
          f" of ticks")
    print(f"  hand-set gate (certainty 0.92 AND margin 3.0) opens on "
          f"{gate['fraction_of_ticks_where_both_signal_tests_pass']:.3%} of ticks")
    print()
    print(json.dumps({"recommended": trade["recommended"],
                      "bootstrap_ci": result["bootstrap_ci_on_mean_ce_at_stop"],
                      "wrote": [str(json_path), str(npz_path)],
                      "total_seconds": result["total_seconds"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
