"""Isolated research (read-only on the living subject; clones only).

R1 pre-registered mis-kill rate: two identical clones from the current save run
the SAME forward experience; arm A reaps normally, arm B never reaps. A reaped
piece whose lifetime credit in B exceeds the alive threshold at the end was a
mis-killed slow-maturing precursor.
R3 true held-out health: items from the train suffix never fed to the subject,
filtered to be shingle-disjoint from both the seen prefix and the selection
pool; subject vs frozen segment-start twin vs n-gram trained on exactly the
prefix the subject has seen. Whole-byte / whole-char / whole-answer exact only.
"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from seed.core import CREDIT_ALIVE_EPS, SeedCore
from seed.organ import CharacterOrgan
from seed.shell import LiveShell
from scripts.world_eval import arithmetic_eval, byte_obs, ngram_eval, seed_eval

WORLD = ROOT / "work/world"
SAVE = WORLD / "subject.json"
FROZEN = WORLD / "subject.json.frozen.json"
R1_STEPS = 2000
SHINGLE = 5
LEAK = 0.6


def shingles(text):
    key = re.sub(r"\W+", "", text.casefold())
    if len(key) < SHINGLE:
        return {key} if key else {text}
    return {key[i:i + SHINGLE] for i in range(len(key) - SHINGLE + 1)}


def run_arm(state, train, offset, steps, *, reap):
    shell = LiveShell(CharacterOrgan(), save_path=None, save_every=0)
    shell.load_state_dict({"core": state, "organ": CharacterOrgan().state_dict(),
                           "step": state["step_index"], "progress": {}})
    if not reap:
        shell.core._reap_neutral = lambda: None
    pos = offset
    for _ in range(steps):
        if shell.organ.unread_count < 2 and pos < len(train):
            chunk = train[pos:pos + 1500]
            shell.organ.feed(chunk)
            pos += len(chunk)
        if not shell.organ.unread_count:
            break
        shell.step_once()
    return shell


def main():
    state = json.loads(SAVE.read_text(encoding="utf-8"))["core"]
    train = (WORLD / "train.txt").read_bytes()
    val = (WORLD / "val.txt").read_bytes()
    offset = state["step_index"] + 1
    out = {"r1": {}, "r3": {}}

    a = run_arm(state, train, offset, R1_STEPS, reap=True)
    b = run_arm(state, train, offset, R1_STEPS, reap=False)
    reaped = [f for f in a.core.growth_state.get("forgotten", [])
              if f.get("reason") == "neutral_reap"]
    b_life = b.core.growth_state.get("lifetime", {})
    mis = [f for f in reaped
           if b_life.get(str(f.get("uid")), {}).get("credit", 0.0) > CREDIT_ALIVE_EPS]
    out["r1"] = {"steps": R1_STEPS, "reaped": len(reaped), "mis_killed": len(mis),
                 "mis_kill_rate": (len(mis) / len(reaped)) if reaped else None,
                 "arm_a_nodes": a.core.node_count, "arm_b_nodes": b.core.node_count}

    seen_prefix = train[:offset]
    prefix_items = seen_prefix.decode("utf-8", errors="replace").split("\n")
    val_items = val.decode("utf-8", errors="replace").split("\n")
    banned = set()
    for text in prefix_items + val_items:
        banned |= shingles(text)
    suffix_items = train[offset:].decode("utf-8", errors="replace").split("\n")
    kept, dropped = [], 0
    for text in suffix_items:
        if not text.strip():
            continue
        sh = shingles(text)
        if sh and len(sh & banned) / len(sh) >= LEAK:
            dropped += 1
            continue
        kept.append(text)
    held = ("\n".join(kept) + "\n").encode("utf-8")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))["core"]
    n = 2048
    out["r3"] = {
        "held_items_kept": len(kept), "held_items_dropped_near_copy": dropped,
        "held_bytes": len(held), "eval_bytes": min(n, len(held) - 1),
        "subject": seed_eval(state, held, n),
        "frozen_twin": seed_eval(frozen, held, n),
        "ngram2_same_prefix_budget": ngram_eval(seen_prefix, held, 2, n),
        "ngram_train_prefix_bytes": len(seen_prefix),
    }
    math_cases = []
    seen_ids = set()
    for text in kept:
        m = re.fullmatch(r"(\d+)([+\-*])(\d+)=(\d+)", text.strip())
        if m:
            a_, op, b_, ans = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)
            qid = f"{a_}{op}{b_}="
            if qid in seen_ids:
                continue
            seen_ids.add(qid)
            math_cases.append({"id": qid, "a": a_, "b": b_, "op": op,
                               "prefix": qid, "answer": ans, "split": "test"})
    out["r3"]["math_held_questions"] = len(math_cases)
    if math_cases:
        out["r3"]["math_subject"] = arithmetic_eval(state, math_cases[:40])
        out["r3"]["math_frozen"] = arithmetic_eval(frozen, math_cases[:40])
    print(json.dumps(out, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
