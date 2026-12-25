"""Run the five dialogue evaluation sets against a dialogue-stage checkpoint.

The model is asked with the *trainer's own serialisation*: `encode_dialogue_prompt`
from `brain3.dialogue_training` renders the history header, the role lines, the
session markers and the trailing `小梦：` prefix, so the evaluation prompt is the
same bytes the SFT course supervised on.  Replies are decoded greedily with the
depth-0 readout (the readout SFT actually supervises), then graded by the rules
the eval sets already carry:

* `expected_facts` / `expected`: every fact must appear (normalised containment),
* `forbidden`: none may appear,
* `order_check`: facts must appear in the recorded order (temporal set),
* anti-flavour set: no template-comfort phrase and a real question mark.

Nothing here is a quality judge: it is the machine-checkable part of the eval
protocol, and its output is a pass rate plus a CSV for the 200-sample manual
review that the protocol requires.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from brain3.dialogue_training import encode_dialogue_prompt

SET_FILES = {
    "anti_flavor": "eval_anti_flavor.jsonl",
    "cross_session": "eval_cross_session.jsonl",
    "temporal_order": "eval_temporal_order.jsonl",
    "correction_update": "eval_correction_update.jsonl",
    "identity_return": "eval_identity_return.jsonl",
}
TEMPLATE_COMFORT = ("别担心", "你已经很", "一切都会", "加油", "我理解你",
                    "想开点", "至少你还", "你已经做得很好")
PUNCTUATION = set(" \t\r\n，。！？、；：“”‘’（）()【】[]…—-,.!?;:\"'")
# The five eval sets were authored separately: two carry the SFT schema
# (`sessions`/`events`/`user_id`), three carry only the prompt surface.  The
# full schema is reconstructed below so that every set is asked with the bytes
# the SFT course used.  Timestamps rotate deterministically because the course
# saw many different dates and a constant one would be a spot the model never
# trained on (the identity is only ever context, never a supervised target).
EVAL_TIMESTAMPS = (
    "2027-03-01T19:40:00+08:00",
    "2027-06-04T10:25:00+08:00",
    "2028-01-12T08:30:00+08:00",
    "2028-11-03T21:15:00+08:00",
    "2029-05-29T18:00:00+08:00",
    "2029-09-19T14:30:00+08:00",
)


def normalize(text: str) -> str:
    return "".join(char for char in str(text) if char not in PUNCTUATION)


def _eval_timestamp(seed: str, index: int) -> str:
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()
    return EVAL_TIMESTAMPS[(int(digest[:8], 16) + index) % len(EVAL_TIMESTAMPS)]


def normalise_eval_row(row: dict) -> dict:
    """Rebuild one eval row in the training schema (`sessions` + `events`).

    `identity_return` already is a training sample, so its event stream is kept
    (truncated at the probe).  The other four sets are converted: prompt turns
    and session turns become ordered events, and the missing identity fields are
    derived deterministically from the row id.
    """
    row_id = str(row.get("id") or row.get("eval_id") or "")
    sessions_in = row.get("sessions") or []
    sessions = [
        {"session_id": str(session.get("session_id") or f"s{index + 1}"),
         "started_at": session.get("started_at") or _eval_timestamp(row_id, index)}
        for index, session in enumerate(sessions_in)
    ]
    events: list[dict] = []
    if row.get("events"):
        probe = row.get("probe_event_id")
        for event in row["events"]:
            events.append(dict(event))
            if probe and event.get("event_id") == probe:
                break
    else:
        if not sessions:
            sessions = [{"session_id": "s1", "started_at": _eval_timestamp(row_id, 0)}]
        if row.get("prompt_user_turns"):
            for index, turn in enumerate(row["prompt_user_turns"]):
                events.append({"event_id": f"p{index}",
                               "session_id": sessions[0]["session_id"],
                               "observed_time": sessions[0]["started_at"],
                               "role": "user", "content": str(turn)})
        else:
            for index, session in enumerate(sessions_in):
                for turn_index, turn in enumerate(session.get("turns") or []):
                    events.append({"event_id": f"e{index}_{turn_index}",
                                   "session_id": sessions[index]["session_id"],
                                   "observed_time": sessions[index]["started_at"],
                                   "role": str(turn.get("role")),
                                   "content": str(turn.get("content") or "")})
            if row.get("question_turn"):
                last = sessions[-1]
                events.append({"event_id": "probe",
                               "session_id": last["session_id"],
                               "observed_time": last["started_at"],
                               "role": "user",
                               "content": str(row["question_turn"])})
    if not events:
        raise ValueError(f"eval row {row_id!r} has no turns to ask")
    user_id = row.get("user_id") or "user_" + hashlib.sha1(
        row_id.encode("utf-8")).hexdigest()[:8]
    return {"user_id": user_id, "sessions": sessions, "events": events}


def build_prompt_ids(tokenizer, row: dict) -> list[int]:
    """Token ids of the exact SFT prompt for one eval row."""
    return encode_dialogue_prompt(tokenizer, normalise_eval_row(row))

def grade_response(set_name: str, row: dict, response: str) -> dict:
    text = normalize(response)
    expected = row.get("expected_facts") or row.get("expected") or []
    forbidden = row.get("forbidden") or []
    order = row.get("order_check") or []
    checks = {
        "expected_facts_present": all(normalize(fact) in text for fact in expected) if expected else True,
        "forbidden_absent": all(normalize(fact) not in text for fact in forbidden) if forbidden else True,
    }
    if set_name == "anti_flavor":
        checks["no_template_comfort"] = not any(phrase in response for phrase in TEMPLATE_COMFORT)
        checks["asks_a_question"] = "？" in response or "?" in response
    order = row.get("order_check")
    if isinstance(order, dict) and order.get("earlier") and order.get("later"):
        earlier = normalize(order["earlier"])
        later = normalize(order["later"])
        earlier_at = text.find(earlier)
        later_at = text.find(later)
        checks["order_kept"] = (earlier_at >= 0 and later_at >= 0
                                and earlier_at < later_at)
    elif isinstance(order, (list, tuple)) and order:
        positions = [text.find(normalize(fact)) for fact in order]
        checks["order_kept"] = (all(position >= 0 for position in positions)
                                and positions == sorted(positions))
    passed = all(checks.values())
    return {"passed": passed, "checks": checks}


def forbid_recent_tokens(logits, generated: list[int], window: int) -> None:
    """Diagnostic decoding control: ban tokens seen in the last `window` steps.

    The model under greedy decoding falls into short repeating loops
    (2026-10-23: 99/99 anti_flavor failures were looped replies without a
    question). This is a measurement/decode-time control, not used by the
    default judging path (window 0 keeps the historic behaviour).
    """
    if window <= 0:
        return
    for token_id in set(generated[-int(window):]):
        logits[token_id] = float("-inf")


def decode_reply(model, tokenizer, prompt_ids: list[int], *, max_new_tokens: int,
                 device: str, eos_id: int = 4, temperature: float = 0.0,
                 top_p: float = 1.0, generator=None, no_repeat_window: int = 0) -> str:
    """Greedy by default; temperature > 0 samples (protocol style reading)."""
    ids = list(prompt_ids)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            tokens = torch.tensor([ids], dtype=torch.long, device=device)
            # `reasoning_logits` requires at least one tick, so ask for one tick
            # with depth collection and decode from depth_logits[0]: that is the
            # same lm_head(causal encoder state) readout the SFT masked CE trains,
            # not the post-tick readout.
            output = model.reasoning_logits(tokens, anchors=[len(ids) - 1],
                                            ticks=1, collect_depths=True)
            depth0 = output["depth_logits"][0]
            logits = depth0.reshape(-1, depth0.shape[-1])
            if float(temperature) <= 0:
                next_id = int(logits[-1].argmax())
            else:
                probs = torch.softmax(logits[-1].float() / float(temperature), dim=-1).cpu()
                sorted_probs, sorted_ids = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                keep = cumulative <= float(top_p)
                keep[0] = True
                candidates = sorted_ids[keep]
                weights = sorted_probs[keep] / sorted_probs[keep].sum()
                index = int(torch.multinomial(weights, 1, generator=generator))
                next_id = int(candidates[index])
            if no_repeat_window:
                forbid_recent_tokens(logits[-1], ids, no_repeat_window)
                next_id = int(logits[-1].argmax())
            if next_id == eos_id:
                break
            ids.append(next_id)
    return tokenizer.decode(ids[len(prompt_ids):])


def run_set(name: str, rows: list[dict], tokenizer, generate) -> dict:
    results = []
    for row in rows:
        prompt_ids = build_prompt_ids(tokenizer, row)
        response = generate(prompt_ids)
        graded = grade_response(name, row, response)
        results.append({"id": row.get("id") or row.get("eval_id"),
                        "prompt": tokenizer.decode(prompt_ids),
                        "response": response, **graded})
    passed = sum(1 for item in results if item["passed"])
    return {"set": name, "total": len(results), "passed": passed,
            "pass_rate": passed / max(1, len(results)), "results": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0 = greedy (main judge); >0 samples replies")
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--no-repeat-window", type=int, default=0,
                        help="diagnostic: ban the last N generated tokens (0 = off)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--human-samples", type=int, default=200)
    args = parser.parse_args()
    sets = {}
    for name, filename in SET_FILES.items():
        path = args.eval_dir / filename
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        if args.limit is not None:
            rows = rows[:args.limit]
        sets[name] = rows
    if args.dry_run:
        from tokenizers import Tokenizer as _Tokenizer

        dry = _Tokenizer.from_file(str(args.tokenizer))
        print(json.dumps({name: {"rows": len(rows),
                                 "first_prompt": dry.decode(build_prompt_ids(dry, rows[0]))}
                          for name, rows in sets.items() if rows}, ensure_ascii=False, indent=2))
        return
    from tokenizers import Tokenizer

    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.dialogue_preference import load_dialogue_checkpoint

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    checkpoint, stage = load_dialogue_checkpoint(args.checkpoint)
    config = BlockLMConfig(**checkpoint["config"])
    model = Brain3BlockLM(config)
    model.load_state_dict(checkpoint["model"])
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        args.device if args.device != "auto" else "cpu")
    model.to(device).eval()
    generator = torch.Generator(device="cpu").manual_seed(int(args.seed))
    reports = {}
    for name, rows in sets.items():
        if not rows:
            continue
        reports[name] = run_set(
            name, rows, tokenizer,
            lambda prompt_ids: decode_reply(model, tokenizer, prompt_ids,
                                            max_new_tokens=args.max_new_tokens,
                                            device=device,
                                            temperature=args.temperature,
                                            top_p=args.top_p, generator=generator,
                                            no_repeat_window=args.no_repeat_window))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "dialogue_eval_report.json").write_text(
        json.dumps({name: {key: value for key, value in report.items() if key != "results"}
                    for name, report in reports.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    samples = [item for report in reports.values() for item in report["results"]]
    with (args.output_dir / "human_review_samples.csv").open("w", encoding="utf-8-sig",
                                                              newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "prompt", "response", "auto_passed"])
        for item in samples[:args.human_samples]:
            writer.writerow([item["id"], item["prompt"], item["response"], item["passed"]])
    print(json.dumps({name: {"total": report["total"], "passed": report["passed"],
                             "pass_rate": report["pass_rate"]}
                      for name, report in reports.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
