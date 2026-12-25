"""Is the model composing, or has it memorised seventy-nine strings?

The training telemetry said `binding_accuracy` was a flat 1.0000.  Reshuffling
the rows every step did not change it, which rules out the obvious explanation --
row 17 always being the same item -- and points at the real one: **the context
text itself is a fingerprint.**  Seventy-nine fixed strings, repeated thousands
of times, are memorisable no matter which row they sit in, and the contract only
ever ruled out the *frequency* shortcut, never memorisation.

The test is the same shape as the §7.0 battery's: hold the items out.  Generate
items the training loop has never seen -- same three families, same generators,
different parameter draws -- and score the trained checkpoint on them.  If it is
at chance on held-out items while at 100% on trained ones, then what was learned
is exactly shell 1 and the honest reading is that the method as built cannot
measure shell 2 at all.

Run it on the box against a real checkpoint, forward only, on CPU.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain3.binding_train import binding_loss, build_block  # noqa: E402
from brain3.binding_holdout_other import (  # noqa: E402
    different_generator_inventory, structural_difference_report,
)
from brain3.contrastive_binding import (  # noqa: E402
    _FILLER, _FRUITS, _HOLDERS, _PEOPLE, _QUOTED_CLAIMS, _SCOPE_PAIRS,
    BindingItem, build_inventory, shortcut_report,
)


#: The seed for the resample.  Any value distinct from the training course's
#: works; this one is fixed so the set is reproducible and so the tool cannot
#: accidentally draw the very items it is trying to hold out.
RESAMPLE_SEED = 0x5EED_0791


def held_out_inventory(encode=None) -> list[BindingItem]:
    """A resample of the *training* generator, from a different seed.

    This used to be a hand-written second copy of the three generators, shifted
    so the parameters differed.  That was a duplicate implementation of the
    supply, and it drifted: all seventy-eight items put the gold **first**, so
    `always_first` was 1.0000 and a model that never picks A scores 0 on the
    whole set no matter what it knows.  The reading printed as 0.1538 against a
    0.2628 chance floor therefore could not be interpreted at all -- it measured
    the set's construction, not the model.

    Adding answer rotation by hand would have fixed this instance and left the
    next drift in place.  Drawing from `brain3.binding_supply` instead makes the
    claim true by construction: this set *is* the training generator with
    different parameter draws, and it inherits all four build-time contracts,
    including the answer-slot rotation and the first-token collision filter.
    """
    from brain3.binding_supply import BindingSupply

    return BindingSupply(seed=RESAMPLE_SEED, encode=encode).draw(len(build_inventory()))


def require_scorable(name: str, items) -> dict:
    """Refuse to score a set that could not measure what it claims to measure.

    Applied to every set this tool reports, not only to the ones that have gone
    wrong.  A holdout whose answer positions are all one slot cannot distinguish
    "does not know" from "does not pick that slot", and its accuracy is then a
    fact about the set rather than about the model -- so the tool stops instead
    of printing a number that invites the wrong conclusion.

    Returns the report so the caller can report the chance floor it checked
    against.
    """
    from brain3.contrastive_binding import answer_position_balance

    report = shortcut_report(items)
    balance = answer_position_balance(items)
    problems = []
    # The property ceiling is **reported, not enforced**.  A four-candidate
    # arithmetic set cannot be free of candidate-property tilts -- the gold's
    # leading digit, its parity, its neighbours -- and demanding below-chance
    # would make the contract unsatisfiable rather than informative.  What matters
    # is that a reader has to beat this number and not only the chance floor: on
    # 2026-10-18 this set's ceiling was 0.556 against a 0.250 chance floor, and it
    # had been 1.000 before two generator fixes.  A *perfect* oracle is the one
    # thing still refused outright, because then the set measures nothing.
    ceiling = report["property_shortcut"]
    if ceiling["worst_trivial_property_policy"] >= 1.0:
        problems.append(
            "a cheap candidate property identifies the gold outright "
            f"({ceiling['per_family']})")
    if not report["contract_holds"]:
        problems.append(f"the frequency shortcut reaches chance ({report['overall']})")
    if not report["gold_never_locally_favoured"]:
        problems.append("a locally more frequent candidate beats the gold")
    if not balance["uniform_within_one_item"]:
        problems.append(
            f"answer positions are not balanced ({balance['per_width']}), so a model "
            f"that never picks one slot scores 0 on the whole set regardless of skill"
        )
    if problems:
        raise SystemExit(
            f"the {name} set cannot be scored as a holdout: " + "; ".join(problems)
        )
    report["answer_position"] = balance
    report["trivial_property_ceiling"] = ceiling["worst_trivial_property_policy"]
    return report


def score(model, tokenizer, items, *, pad_id, ticks: int, device,
          anchor: str = "correct") -> dict:
    """Score items at one of the two anchor positions that define this bug.

    `correct` is the last prefix token, the position a causal LM's logits need
    in order to predict the answer.  `on_answer` is the pre-2026-10-18 position,
    sitting on the answer token itself.  `build_block` exposes the answer's
    index as `prefix_chars`, so the ablation needs no change to the training
    module -- the packed block is identical and only the read moves.
    """
    if anchor not in ("correct", "on_answer"):
        raise ValueError(f"unknown anchor {anchor!r}")
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    block = build_block(items, encode, pad_id=pad_id, max_rows=len(items),
                        step_index=0)
    read_at = block.prefix_chars if anchor == "on_answer" else block.prefix_chars - 1
    block = type(block)(**{**block.__dict__, "tokens": block.tokens.to(device),
                           "anchor": read_at})
    with torch.no_grad():
        _, stats = binding_loss(model, block, ticks=ticks)
    return stats


def z_against_chance(reading: dict) -> float:
    """How many standard errors this set's accuracy sits from its chance floor.

    The third version of `verdict_for` used `chance + 0.02`, a fixed margin, and
    that was wrong the same way the first two were.  On 79 items the standard
    error of accuracy is `sqrt(p(1-p)/n)` = **0.0518**, so a 0.02 margin is well
    inside the noise: it calls a reading "above chance" for a set that is
    within one sigma of chance.  Measured, the resample scored 0.3544 against a
    0.3049 floor -- a gap of 0.0495, **z = +0.96** -- and the fixed margin
    accepted it, so the tool announced `learned_the_templates_not_the_skill` on
    a difference it could not distinguish from zero.

    The margin is now derived from the sample size instead of assumed, and the z
    is reported next to every set so a reader can see the noise scale rather
    than take the verdict's word for it.  Two sigma is the project's standing
    rule for calling a difference a result rather than a fluctuation.
    """
    accuracy = float(reading["binding_accuracy"])
    chance = float(reading["chance"])
    items = int(reading["items"])
    if items <= 0 or not (0.0 < chance < 1.0):
        return float("nan")
    error = math.sqrt(chance * (1.0 - chance) / items)
    if error <= 0.0:
        return float("nan")
    return (accuracy - chance) / error


#: Two standard errors.  Below this a difference is a fluctuation, and a verdict
#: that names a failure or a success on a fluctuation is the exact defect this
#: function has now committed three times.
Z_THRESHOLD = 2.0


def _above_chance(reading: dict) -> bool:
    return z_against_chance(reading) > Z_THRESHOLD


def verdict_for(trained: dict, held_out: dict,
                different_generator: dict | None = None) -> str:
    """Name the reading against *chance*, not against the other set.

    This function has now been wrong twice, both times in the same way: it named
    a failure the numbers did not support.

    * First version: any gap above 0.15 was `memorised_strings`.  On the run that
      produced the anchor fix it fired on trained = chance (0.3038 against a
      0.3049 floor) and held-out = *below* chance (0.1282 against 0.2628), so the
      "gap" was one set being wrong and the label claimed memorisation the
      trained number denies outright.
    * Second version added `learned_the_templates_not_the_skill`, and reached it
      whenever *both* held-out sets sat at or below chance.  Measured on step
      1,115,782 the resample scored 0.1538 (chance 0.2628) and the
      different-generator set 0.2278 (chance 0.3049) -- both **below** chance --
      and the verdict announced that the templates had been learned.  Nothing
      about a model scoring below chance on every unseen set supports a claim
      that it learned anything.

    So the rule is one-directional and every claim requires the set that supports
    it to be **above chance**, never merely above another set:

    * trained at chance -> nothing was learned at this reading position;
    * trained high, resample at chance -> the training items were memorised and
      nothing transferred, whatever the other set says;
    * trained high, resample high, different generator at chance -> the templates
      were learned and the skill was not -- the specific failure only two
      rulers can see;
    * both high -> it generalises past the items it was trained on.
    """
    if not _above_chance(trained):
        return "nothing_learned_at_the_correct_anchor"
    if not _above_chance(held_out):
        return "memorised_strings"
    if different_generator is not None and not _above_chance(different_generator):
        return "learned_the_templates_not_the_skill"
    return "generalises_past_the_training_items"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "brain3.pt"))
    parser.add_argument("--tokenizer", default=str(ROOT / "tools" / "tokenizer_128k.json"))
    parser.add_argument("--ticks", type=int, default=2)
    parser.add_argument("--output", default=str(ROOT / "eval" / "comprehension" / "binding_holdout.json"))
    args = parser.parse_args()

    from tokenizers import Tokenizer

    from brain3.block_lm import BlockLMConfig, Brain3BlockLM

    tokenizer = Tokenizer.from_file(args.tokenizer)
    pad_id = tokenizer.token_to_id("<|endoftext|>") or 0
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False,
                            mmap=True)
    model = Brain3BlockLM(BlockLMConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    device = torch.device("cpu")

    trained = build_inventory()
    # The resample is drawn from the real supply, so it is checked at draw time
    # too; `require_scorable` re-checks here because a set this tool *reports* has
    # to be verifiably scorable regardless of how it was produced.
    unseen = held_out_inventory()
    overlap = {item.context for item in trained} & {item.context for item in unseen}
    if overlap:
        raise SystemExit(
            f"the held-out set shares {len(overlap)} contexts with training, so it "
            "is not held out. Nothing was written."
        )

    # The second held-out set.  `unseen` is a resample of the training
    # templates, so it can separate "learned the skill" from "memorised the
    # items" but NOT "learned no skill" from "learned the templates".  This one
    # is built by a different generator -- subtract-then-double instead of add,
    # a 被 passive instead of 对, a negated premise instead of a universal one --
    # so a high score on `unseen` and a low score here means the templates and
    # not the skill.  The structural difference is verified before scoring, and
    # the run aborts rather than reporting a number for a set that quietly
    # shares an operation with training.
    other = different_generator_inventory(0)
    difference = structural_difference_report(other, trained)
    if not (difference["every_marker_absent_from_training"]
            and difference["every_marker_present_in_holdout"]
            and difference["quantifier_answer_moved"]
            and not difference["shared_contexts_with_training"]):
        raise SystemExit(
            "the different-generator set is not actually different from "
            f"training, so its score would mean nothing: {difference}"
        )

    # Every reported set goes through the same gate.  The 78-item resample
    # shipped once with `always_first` at 1.0000 -- all golds in slot A -- and its
    # 0.1538 was printed beside a 0.2628 chance floor and read as "worse than
    # chance", when on that set a model that never picks A scores 0 whatever it
    # knows.  The gate is on all four sets, not on the one that slipped.
    trained_report = require_scorable("training inventory", trained)
    unseen_report = require_scorable("resampled", unseen)
    other_report = require_scorable("different-generator", other)
    trained_at = {
        anchor: score(model, tokenizer, trained, pad_id=pad_id, ticks=args.ticks,
                      device=device, anchor=anchor)
        for anchor in ("correct", "on_answer")
    }
    other_scored = score(model, tokenizer, other, pad_id=pad_id, ticks=args.ticks,
                         device=device)
    result = {
        "schema": "brain3-binding-holdout/v3",
        "checkpoint_step": int(checkpoint["global_step"]),
        "ticks": args.ticks,
        "trained": {
            "items": len(trained),
            "chance": trained_report["overall"]["chance"],
            **trained_at["correct"],
        },
        "held_out": {
            "items": len(unseen),
            "chance": unseen_report["overall"]["chance"],
            "shortcut_accuracy": unseen_report["overall"]["shortcut_accuracy"],
            "why": "a resample of the training generators with different "
                   "parameter draws: separates memorising the items from "
                   "learning the skill",
            **score(model, tokenizer, unseen, pad_id=pad_id, ticks=args.ticks,
                    device=device),
        },
        "different_generator": {
            "items": len(other),
            "chance": other_report["overall"]["chance"],
            "shortcut_accuracy": other_report["overall"]["shortcut_accuracy"],
            "why": "built by a generator that states operations the training "
                   "supply never states -- subtract then double, a 被 passive, "
                   "a negated premise -- so it separates learning the skill "
                   "from learning the three templates",
            "structural_difference": difference,
            **other_scored,
        },
        "trained_at_buggy_anchor": {
            "why": (
                "the same checkpoint and the same packed rows, read at the "
                "pre-2026-10-18 anchor sitting on the answer token; this is what "
                "the run that reported binding_accuracy 1.0000 was actually "
                "measuring, and the difference between the two numbers is the "
                "whole finding"
            ),
            **trained_at["on_answer"],
        },
    }
    ceilings = {"trained": trained_report.get("trivial_property_ceiling"),
                "held_out": unseen_report.get("trivial_property_ceiling"),
                "different_generator": other_report.get("trivial_property_ceiling")}
    for key in ("trained", "held_out", "different_generator"):
        result[key]["z_against_chance"] = round(z_against_chance(result[key]), 3)
        result[key]["z_threshold"] = Z_THRESHOLD
        result[key]["above_chance"] = _above_chance(result[key])
        result[key]["trivial_property_ceiling"] = ceilings.get(key)
        result[key]["beats_ceiling"] = bool(
            result[key]["binding_accuracy"] > (ceilings.get(key) or 1.0))
    result["gap_accuracy"] = (result["trained"]["binding_accuracy"]
                              - result["held_out"]["binding_accuracy"])
    result["gap_to_different_generator"] = (
        result["trained"]["binding_accuracy"]
        - result["different_generator"]["binding_accuracy"])
    result["verdict"] = verdict_for(
        result["trained"], result["held_out"],
        result["different_generator"])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
