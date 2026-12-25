"""Which learning shell is the model in?  Measure it instead of arguing about it.

An LLM nests four kinds of competence, and each is a different thing to learn:

  shell 0  token frequency          P(w)
  shell 1  local co-occurrence      P(w_t | w_{t-1..t-k})
  shell 2  long-range binding       the answer depends on the evidence
  shell 3  abstraction / reasoning

Shell 0 and 1 are memorisable: one example per fact suffices, and no internal
representation is required.  Shell 2 is the first thing that cannot be
memorised, because it needs a state that means something independently of the
surface string.  That is why the transition people call grokking looks sudden --
shell 1 keeps improving invisibly underneath while shell 2 is still losing every
argmax.

So: measure the model against shells 0 and 1 on the *same* frozen held-out set
the ruler uses.  A model that cannot beat a bigram table on held-out text has no
business talking about shell 2, and the number settles it in one line.

Nothing here imports the model.  These are the reference floors every reading
has to be read against.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "eval" / "chinese_clean"


def load_blocks() -> np.ndarray:
    return np.load(CLEAN / "blocks.npy", mmap_mode="r", allow_pickle=False)


def token_frequencies(ids: np.ndarray, vocab: int) -> np.ndarray:
    counts = np.bincount(np.asarray(ids).ravel(), minlength=vocab).astype(np.float64)
    return counts / max(1.0, counts.sum())


def unigram_ce(targets: np.ndarray, distribution: np.ndarray, vocab: int) -> float:
    """Cross entropy of the fixed unigram table, in nats."""
    total = 0.0
    for token in np.asarray(targets).ravel():
        total -= math.log(max(distribution[token], 1e-12))
    return total / max(1, len(targets))


def bigram_ce(fit_blocks: np.ndarray, score_blocks: np.ndarray,
              distribution: np.ndarray, vocab: int, alpha: float) -> float:
    """Interpolated bigram CE: fit on corpus text, score on the held-out set.

    Fit and score on *disjoint* text on purpose.  The first version fit on one
    4096-token block of a 128k vocabulary, so almost every held-out token was
    unseen and the "floor" came out at 27 nats -- a number that says nothing
    about the model, only about how little text it had been given.  A word
    frequency table is fit on as much text as is available; so is this.
    """
    table: dict[int, Counter[int]] = defaultdict(Counter)
    for block in fit_blocks:
        row = np.asarray(block).ravel()
        for left, right in zip(row[:-1], row[1:]):
            table[int(left)][int(right)] += 1
    total = 0.0
    count = 0
    for block in score_blocks:
        row = np.asarray(block).ravel()
        for left, right in zip(row[:-1], row[1:]):
            seen = table.get(int(left))
            if not seen:
                # Unseen left context: the model cannot know it either.
                total -= math.log(max(distribution[int(right)], 1e-12))
                count += 1
                continue
            denominator = sum(seen.values()) + alpha * vocab
            probability = (seen.get(int(right), 0) + alpha * distribution[int(right)]) / denominator
            total -= math.log(max(probability, 1e-12))
            count += 1
    return total / max(1, count)


def load_fit_blocks(count: int) -> np.ndarray:
    """A large sample of real training text, from the course corpus if present."""
    candidates = sorted((ROOT / "corpus_batches").glob("*/train_blocks*.npy"))
    if not candidates:
        raise SystemExit(
            "no corpus blocks found; the floor needs real text to fit on, and "
            "fitting on the held-out set would be the memorisation this is "
            "meant to measure against"
        )
    path = candidates[-1]
    blocks = np.load(path, mmap_mode="r", allow_pickle=False)
    return blocks[:count]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-blocks", type=int, default=2000)
    parser.add_argument("--output", default=str(ROOT / "eval" / "chinese_clean" / "shells.json"))
    args = parser.parse_args()

    blocks = load_blocks()
    vocab = int(max(int(np.asarray(b).max()) for b in blocks)) + 1
    fit_blocks = load_fit_blocks(args.fit_blocks)
    distribution = token_frequencies(fit_blocks, vocab)
    targets = np.asarray(blocks).ravel()

    result = {
        "schema": "brain3-learning-shell-floors/v1",
        "source": "eval/chinese_clean (the ruler's own frozen held-out set)",
        "fit_blocks": int(len(fit_blocks)),
        "fit_tokens": int(sum(np.asarray(b).size for b in fit_blocks)),
        "score_blocks": int(len(blocks)),
        "score_tokens": int(targets.size),
        "unigram_ce_nats": unigram_ce(targets, distribution, vocab),
        "bigram_ce_nats": bigram_ce(fit_blocks, blocks, distribution, vocab, alpha=0.5),
    }
    result["unigram_ppl"] = math.exp(result["unigram_ce_nats"])
    result["bigram_ppl"] = math.exp(result["bigram_ce_nats"])
    # The model reading to compare against, from the ruler.
    ruler = CLEAN / "latest.json"
    if ruler.is_file():
        model = json.loads(ruler.read_text(encoding="utf-8"))
        result["model_ce_nats"] = model.get("ce")
        result["model_ppl"] = model.get("ppl")
        result["model_step"] = model.get("checkpoint_step")
        if result.get("model_ce_nats"):
            result["model_minus_unigram_nats"] = (
                result["model_ce_nats"] - result["unigram_ce_nats"]
            )
            result["model_beats_bigram"] = (
                result["model_ce_nats"] < result["bigram_ce_nats"]
            )
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
