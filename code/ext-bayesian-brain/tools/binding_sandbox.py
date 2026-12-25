"""A minutes-long replica of the production binding failure, at 1/400th scale.

Why this exists
---------------

Production measured, on the frozen seventy-nine items: 1.0000 on the trained
items and **0.1538 / 0.2278 on two held-out sets** -- both inside the noise of
their chance floors.  The model memorised strings and nothing transferred.  The
documented response was to make the supply unbounded, which is implemented, but
"unbounded supply fixes it" is a hypothesis, and the only prior evidence for it
is an archived run from 2026-10-11 that cannot be reproduced: its 160-dim base
checkpoint is **not in the archive** (no archived checkpoint has dim 160 or vocab
32000), so the 85% held-out number cannot be re-run as it stands.

That earlier run is still the most important thing in the archive.  Same FULL F,
1500 steps, 47 seconds, **85.4% on twelve unseen worlds**, swap margin correct
83%, and it trained on `fresh_worlds_each_update` -- a fresh item every update,
which is exactly the unbounded supply.  So the method that worked then is the
method just built, on an architecture that still exposes every API the run used.
This module rebuilds the comparison from scratch at a scale that fits in an
afternoon of CPU, using the **current** architecture.

What it measures, and why the design is what it is
--------------------------------------------------

Phase 0 trains a 160-dim model on real Chinese blocks.  That is production's
state in miniature -- 4.7e9 tokens in, and a documented `context_identity_bypass`
whose identity gate lets the encoder be lazy about addressing.  Then two arms
start from **the same weights**:

* **A -- unbounded supply.**  `brain3.binding_supply.BindingSupply`, a fresh
  batch every step.
* **B -- the frozen seventy-nine.**  Exactly what production ran, so this arm
  should reproduce the memorisation.  If it does not, the sandbox is not a replica
  and nothing it says about arm A counts.

Every arm is scored with the **production** instruments, imported not copied:
`brain3.binding_train.build_block` / `binding_loss` for the objective,
`brain3.binding_supply` for arm A's items, and `tools/binding_holdout.py`'s two
holdout sets plus its two-standard-error gate for the verdicts.  A sandbox that
re-implements the thing it is testing cannot catch a bug in the thing.

The third number is the mechanism.  Production recorded that the contextual
address separates from token identity by only ~4% (cosine 0.96, mean absolute
difference 0.0127) and that "the Foundation objective never rewards using
contextual addressing".  If arm A moves that number while arm B does not, the
mechanism is named and not just the symptom -- and that number becomes something
to watch on production too.

What it decides
---------------

* A transfers, B does not  -> the supply was the defect.  Continue the existing
  checkpoint; no retrain.
* Neither transfers      -> the objective or the read path, not the supply, is
  the defect, and a from-scratch retrain does not follow either -- a design
  change would be needed, and that invalidates the weights by itself.
* A transfers at small scale but production does not -> dilution, not capacity:
  one binding step in ten against 4.7e9 dense tokens is the wrong dose.

Nothing here touches `checkpoints/brain3.pt`, the plan, or the training box.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(ROOT), str(ROOT / "tools")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from brain3.binding_supply import BindingSupply  # noqa: E402
from brain3.binding_train import BindingBlock, binding_loss, build_block  # noqa: E402
from brain3.block_lm import BlockLMConfig, Brain3BlockLM  # noqa: E402
from brain3.contrastive_binding import build_inventory  # noqa: E402

#: Small enough to train on a laptop CPU in minutes, and built from the *current*
#: architecture rather than the 2026-10-11 one.  `context_identity_bypass=True`
#: is deliberate and load-bearing: it is the setting under which production
#: recorded cosine 0.96 between contextual and token-identity keys, so leaving it
#: on is what makes the address measurement comparable.
SANDBOX_CONFIG = dict(
    vocab_size=32000, dim=160, conv_channels=64,
    dilations=(1, 2, 4, 8, 16, 32), context_residual_dilations=(1, 2, 4, 8),
    context_identity_bypass=True,
    ticks=4, n_anchors=32, mismatch_observed_dim=64,
    cognitive_expansion_hidden=512, cognitive_expansion_blocks=2,
)


# --------------------------------------------------------------- the base


def train_text_base(model, blocks, *, steps, batch, block, lr, device, seed):
    """Phase 0: real Chinese, real objective.  This is the state production is in."""
    generator = torch.Generator().manual_seed(seed)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses = []
    start = time.perf_counter()
    model.train()
    for step in range(steps):
        index = torch.randint(0, blocks.shape[0], (batch,), generator=generator)
        chunk = torch.from_numpy(
            np.ascontiguousarray(blocks[np.sort(index)][:, :block]).astype(np.int64)
        ).to(device)
        states = model.encode_causal_sequence(chunk)
        features = states[:, :-1].reshape(-1, states.shape[-1])
        logits = model.lm_head(features)
        loss = F.cross_entropy(logits, chunk[:, 1:].reshape(-1))
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        losses.append(float(loss.detach()))
        if step % max(1, steps // 10) == 0:
            print(f"  base step {step:5d}/{steps}  ce {losses[-1]:.4f}"
                  f"  ({time.perf_counter() - start:.0f}s)", flush=True)
    return {"steps": steps, "first_ce": losses[0], "last_ce": sum(losses[-20:]) / 20,
            "seconds": round(time.perf_counter() - start, 1)}


# ------------------------------------------------------- the address metric


@torch.no_grad()
def address_separation(model, blocks, *, device, sample=256, block=512):
    """Two address numbers, because one of them means the opposite at birth.

    `cosine_contextual_vs_identity` is production's recorded figure -- the same
    token's **contextual** key against its **token-identity** key, measured at
    0.96 on the real checkpoint, i.e. the context contributed about 4%.  **At
    random initialisation this is near 0.00, not near 0.96**, because the two are
    unrelated random projections until training pulls them together.  So only its
    *trajectory* is comparable to production: if binding training pushes it up
    towards 1.0, addressing is collapsing onto token identity, which is the failure
    the architecture doc describes.  Reading the untrained value as "great
    separation" would invert the sign of the finding.

    `cosine_same_token_other_context` asks the complementary question -- does the
    same token get a *different* address in a different context.  1.0 would mean
    the context is ignored entirely.  This one has a meaningful value from birth.

    The identity key is built by running the address projection on the gated
    embedding alone, with no context in it -- exactly the shortcut
    `context_identity_bypass` opens.
    """
    model.eval()
    tokens = torch.from_numpy(
        np.ascontiguousarray(blocks[:2, :block]).astype(np.int64)).to(device)
    states = model.encode_causal_sequence(tokens)
    embedded = model._apply_growth_gate(model.encoder.embedding(tokens))

    contextual = model._address(states[:, 1:-1])
    identity = model._address(embedded[:, 1:-1])
    unit_context = F.normalize(contextual, dim=-1)
    unit_identity = F.normalize(identity, dim=-1)

    # Same token id, deliberately a different position, so a different context.
    positions = torch.arange(tokens.shape[1] - 2, device=device)
    flip = (positions + tokens.shape[1] // 2) % (tokens.shape[1] - 2)
    other = torch.gather(unit_context, 1,
                         flip.view(1, -1, 1).expand(2, -1, unit_context.shape[-1]))

    # `sample` caps how many positions are compared.  It has to select *valid*
    # positions, not truncate the validity mask -- taking the first `sample` entries
    # of a boolean mask indexes with the wrong length and dies, which is what the
    # first smoke run did.
    valid = tokens[:, 1:-1].reshape(-1).nonzero(as_tuple=True)[0]
    picked = valid[:sample] if valid.numel() > sample else valid

    def mean_cosine(left, right):
        flat_left = left.reshape(-1, left.shape[-1])[picked]
        flat_right = right.reshape(-1, right.shape[-1])[picked]
        return round(float((flat_left * flat_right).sum(-1).mean()), 6)

    result = {
        "cosine_contextual_vs_identity": mean_cosine(unit_context, unit_identity),
        "cosine_same_token_other_context": mean_cosine(unit_context, other),
        "mean_abs_diff_contextual_vs_identity": round(float(
            (contextual - identity).abs().reshape(-1, contextual.shape[-1])[picked].mean()), 6),
        "identity_gate_norm": round(float(
            model.encoder.identity_residual_gate.norm()), 4)
        if getattr(model.encoder, "identity_residual_gate", None) is not None else None,
        "sampled_positions": int(picked.numel()),
        "read_this": (
            "cosine_contextual_vs_identity is ~0 at birth and ~0.96 on the real "
            "checkpoint; only its direction across arms is comparable. "
            "cosine_same_token_other_context is meaningful from birth."
        ),
    }
    return result


# --------------------------------------------------------- the binding arms


def _pack(items, encode, pad_id, rows, step_index, device):
    block = build_block(items, encode, pad_id=pad_id, max_rows=rows,
                        step_index=step_index)
    block = BindingBlock(**{**block.__dict__, "tokens": block.tokens.to(device)})
    return block


def train_binding(model, items_for, *, steps, rows, ticks, lr, pad_id, encode,
                  device, seed, label):
    """Train the production binding objective and return the loss curve."""
    generator = torch.Generator().manual_seed(seed)
    del generator  # the supply and build_block are already seeded by the caller
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    curve = []
    start = time.perf_counter()
    model.train()
    for step in range(steps):
        items = items_for(step)
        block = _pack(items, encode, pad_id, rows, step, device)
        loss, stats = binding_loss(model, block, ticks=ticks)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        curve.append({"step": step, "loss": round(float(loss.detach()), 5),
                      "binding_accuracy": round(stats["binding_accuracy"], 4),
                      "binding_margin": round(stats["binding_margin"], 4)})
        if step % max(1, steps // 8) == 0:
            print(f"  {label} step {step:5d}/{steps}  loss {curve[-1]['loss']:.4f}"
                  f"  acc {curve[-1]['binding_accuracy']:.4f}"
                  f"  margin {curve[-1]['binding_margin']:+.3f}"
                  f"  ({time.perf_counter() - start:.0f}s)", flush=True)
    return curve


@torch.no_grad()
def score(model, items, *, pad_id, ticks, encode, device):
    block = _pack(items, encode, pad_id, len(items), 0, device)
    _, stats = binding_loss(model, block, ticks=ticks)
    # `binding_loss` returns only what the loss computed.  The chance floor and the
    # item count are properties of the *set*, and every verdict in this project is
    # measured against them, so they are attached here rather than at each call
    # site -- a missing floor made the first smoke run die on a KeyError.
    return {**stats,
            "items": len(items),
            "chance": sum(1.0 / len(item.candidates) for item in items) / len(items)}


# ------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(ROOT / "corpus_out" / "train_blocks.npy"))
    parser.add_argument("--tokenizer",
                        default=str(ROOT / "corpus_out" / "tokens" / "tokenizer.json"))
    parser.add_argument("--output",
                        default=str(ROOT / "eval" / "comprehension" / "binding_sandbox.json"))
    parser.add_argument("--base-steps", type=int, default=4000)
    parser.add_argument("--binding-steps", type=int, default=1200)
    parser.add_argument("--rows", type=int, default=24)
    parser.add_argument("--ticks", type=int, default=2)
    parser.add_argument("--base-lr", type=float, default=3e-4)
    parser.add_argument("--binding-lr", type=float, default=1e-4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--block", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261018)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--save-weights", default=None,
                        help="write the base and both arm states here, so a later "
                             "re-measurement costs seconds instead of another half "
                             "hour of base training")
    parser.add_argument("--load-weights", default=None,
                        help="reuse states written by --save-weights and go "
                             "straight to measurement")
    args = parser.parse_args()

    from tokenizers import Tokenizer

    import binding_holdout as bh
    from brain3.binding_holdout_other import different_generator_inventory

    torch.manual_seed(args.seed)
    torch.set_num_threads(min(14, torch.get_num_threads() + 4))
    device = torch.device(args.device)

    tokenizer = Tokenizer.from_file(args.tokenizer)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    pad_id = tokenizer.token_to_id("<|endoftext|>") or 0
    blocks = np.load(args.corpus, mmap_mode="r")

    # The holdout sets, with the same gate production uses.  If one of these
    # cannot be scored as a holdout the sandbox refuses to continue, because a
    # sandbox that reports an unscorable number teaches the wrong lesson.
    frozen = bh.require_scorable("training inventory", build_inventory())
    resample = bh.require_scorable("resampled", bh.held_out_inventory())
    other = bh.require_scorable("different-generator", different_generator_inventory(0))
    print(f"holdouts ok: chance {resample['overall']['chance']:.4f} "
          f"z_threshold {bh.Z_THRESHOLD}", flush=True)

    def chance_of(report):
        return {"chance": report["overall"]["chance"], "items": len(
            [i for i in build_inventory()])}

    def measure(model, tag):
        trained = score(model, build_inventory(), pad_id=pad_id, ticks=args.ticks,
                        encode=encode, device=device)
        resampled = score(model, bh.held_out_inventory(), pad_id=pad_id,
                          ticks=args.ticks, encode=encode, device=device)
        cross = score(model, different_generator_inventory(0), pad_id=pad_id,
                      ticks=args.ticks, encode=encode, device=device)
        rows = {}
        for name, reading in (("trained", trained), ("resampled", resampled),
                              ("different_generator", cross)):
            rows[name] = {**reading,
                          "z_against_chance": round(bh.z_against_chance(reading), 3),
                          "above_chance": bh._above_chance(reading)}
        verdict = bh.verdict_for(rows["trained"], rows["resampled"],
                                 rows["different_generator"])
        address = address_separation(model, blocks, device=device, block=args.block)
        print(f"  [{tag}] trained {rows['trained']['binding_accuracy']:.4f}"
              f"  resampled {rows['resampled']['binding_accuracy']:.4f}"
              f" (z {rows['resampled']['z_against_chance']:+.2f})"
              f"  cross-generator {rows['different_generator']['binding_accuracy']:.4f}"
              f" (z {rows['different_generator']['z_against_chance']:+.2f})"
              f"  -> {verdict}", flush=True)
        print(f"  [{tag}] address  ctx-vs-identity "
              f"{address['cosine_contextual_vs_identity']:+.4f}"
              f"  same-token-other-context "
              f"{address['cosine_same_token_other_context']:.4f}"
              f"  identity_gate_norm {address['identity_gate_norm']}", flush=True)
        return {"scores": rows, "verdict": verdict, "address": address}

    result = {"schema": "brain3-binding-sandbox/v1", "config": {
        **SANDBOX_CONFIG, "base_steps": args.base_steps,
        "binding_steps": args.binding_steps, "rows": args.rows,
        "ticks": args.ticks, "seed": args.seed, "device": str(device),
        "base_lr": args.base_lr, "binding_lr": args.binding_lr,
        "block": args.block, "batch": args.batch},
        "chance": {"resampled": chance_of(resample)["chance"],
                   "z_threshold": bh.Z_THRESHOLD}}

    model = Brain3BlockLM(BlockLMConfig(**SANDBOX_CONFIG)).to(device)
    print(f"model built: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params",
          flush=True)

    saved = Path(args.save_weights) if args.save_weights else None
    if saved is not None:
        saved.parent.mkdir(parents=True, exist_ok=True)

    if args.load_weights:
        # Re-measure without retraining.  The first version of this sandbox saved
        # nothing, so every instrument fix forced another half hour of base
        # training -- and this run has already found two instrument defects, one of
        # which invalidated the first result outright.
        blob = torch.load(args.load_weights, map_location=device, weights_only=False)
        base_state = {k: v.to(device) for k, v in blob["base"].items()}
        print(f"loaded base state from {args.load_weights}", flush=True)
        result["base"] = blob.get("base_report", {"reused": True})
        model.load_state_dict(base_state)
        result["before_binding"] = measure(model, "base")
        arms = {}
        for name in ("A_unbounded", "B_frozen79"):
            if name in blob.get("arms", {}):
                state = {k: v.to(device) for k, v in blob["arms"][name].items()}
                model.load_state_dict(state)
                arms[name] = measure(model, name)
        result["arms"] = arms
        result["verdict"] = sandbox_verdict(arms)
        _write(args.output, result)
        print(json.dumps({"verdict": result["verdict"]}, ensure_ascii=False, indent=2),
              flush=True)
        print("SAVED", args.output, flush=True)
        return

    print("phase 0: real Chinese text, so the base is production's state in miniature",
          flush=True)
    birth_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    result["base"] = train_text_base(
        model, blocks, steps=args.base_steps, batch=args.batch, block=args.block,
        lr=args.base_lr, device=device, seed=args.seed)
    # Cloned **after** the text phase, not before.  Cloning before meant
    # `--save-weights` stored the untrained model, so `--load-weights` measured a
    # different thing than the run it was supposed to reproduce -- and the first
    # version of this check reported the mismatch rather than assuming it away.
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    result["before_binding"] = measure(model, "base")

    arms = {}
    del birth_state
    for name, unbounded in (("A_unbounded", True), ("B_frozen79", False)):
        print(f"phase 1: arm {name}", flush=True)
        model.load_state_dict(base_state)
        model.to(device)
        if unbounded:
            # A fixed per-arm offset, not `hash(name)`: string hashing is salted
            # per process, so the item stream would differ between two runs of the
            # same command and the run's own evidence would not be replayable.
            supply = BindingSupply(seed=args.seed + (0 if unbounded else 500_000),
                                   encode=encode)
            items_for = lambda step: supply.draw(args.rows)  # noqa: E731
            supply_report = None
        else:
            frozen_items = build_inventory()
            items_for = lambda step: frozen_items  # noqa: E731
            supply_report = None
        curve = train_binding(
            model, items_for, steps=args.binding_steps, rows=args.rows,
            ticks=args.ticks, lr=args.binding_lr, pad_id=pad_id, encode=encode,
            device=device, seed=args.seed, label=name)
        measured = measure(model, name)
        measured["curve"] = curve
        if saved is not None:
            measured["state"] = {k: v.detach().cpu().clone()
                                 for k, v in model.state_dict().items()}
        arms[name] = measured

    result["arms"] = arms
    result["verdict"] = sandbox_verdict(arms)

    if saved is not None:
        torch.save({
            "status": "SANDBOX_RESEARCH_ONLY",
            "config": SANDBOX_CONFIG,
            "seed": args.seed,
            "base_report": result["base"],
            "base": {k: v.detach().cpu().clone() for k, v in base_state.items()},
            "arms": {name: arms[name]["state"] for name in arms
                     if "state" in arms[name]},
        }, saved)
        print("SAVED_WEIGHTS", saved, flush=True)
        for name in arms:
            arms[name].pop("state", None)

    _write(args.output, result)
    print(json.dumps({"verdict": result["verdict"]}, ensure_ascii=False, indent=2),
          flush=True)
    print("SAVED", args.output, flush=True)


def _write(output, result):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def sandbox_verdict(arms: dict) -> dict:
    """Name the reading, and refuse to name it unless the control reproduced.

    Arm B is the control, and the thing it has to reproduce is production's
    failure: **memorise without transferring**.  Both halves of that matter.  An
    earlier version only checked that arm B could learn its own items, which let
    "both arms transferred" fall through to `ambiguous` -- but a sandbox in which
    the frozen seventy-nine *does* generalise is not a replica of what was
    measured on production, so arm A's number would be about the sandbox.  That
    is now the first branch, and a test pins it.
    """
    a = arms["A_unbounded"]
    b = arms["B_frozen79"]
    if not b["scores"]["trained"]["above_chance"]:
        return {"name": "sandbox_invalid",
                "why": "the frozen arm did not even learn its own items, so this is "
                       "not a replica of production and neither arm means anything"}
    if b["scores"]["different_generator"]["above_chance"]:
        return {"name": "sandbox_invalid",
                "why": "the frozen seventy-nine TRANSFERRED here, which production "
                       "measured it not doing (0.1538 / 0.2278 against a 0.3049 "
                       "floor); a sandbox where the failure does not reproduce cannot "
                       "say whether the fix works"}
    if a["scores"]["different_generator"]["above_chance"]:
        return {"name": "the_supply_was_the_defect",
                "why": "unbounded supply transfers to a generator the training supply "
                       "never states, while the frozen seventy-nine memorises without "
                       "transferring -- which is production's failure exactly",
                "action": "continue the existing checkpoint; a from-scratch retrain "
                          "buys nothing, because the checkpoint is not what was wrong"}
    return {"name": "not_the_supply",
            "why": "neither supply transfers, so the defect is the objective or the "
                   "read path; a from-scratch retrain does not follow from that "
                   "either, because a retrain of the same design reproduces it",
            "action": "change the objective or the addressing; that change invalidates "
                      "the weights by itself, so there is no need to spend four days "
                      "reproducing the same failure from scratch"}


if __name__ == "__main__":
    main()
