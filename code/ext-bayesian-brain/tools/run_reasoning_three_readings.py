"""推理阶段三读数评测（连续思维体口径，不用 0 拍稠密读出）：

1. 强制深度 PPL：对 dev 题答案 token，在 ticks=0..MAX 的每一拍上算 CE（同一 F 展开）；
2. 停止策略读数：每题的 best depth（CE 最低的拍）分布 + 平均 best depth；
3. 生成准确率：用思考路径（ticks=T）逐 token 生成答案，与答案字符串比对；
另外报告 0 拍稠密读出（decode_reply）作为对照，说明多拍是否真的有用。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from brain3.learning_stages import LearningStage  # noqa: E402
from brain3.reasoning_training import reasoning_example  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path,
                        default=REPO / "tools" / "tokenizer_128k.json")
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--max-ticks", type=int, default=6)
    parser.add_argument("--gen-ticks", type=int, default=3,
                        help="readout tick used for free generation (best forced CE)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from tokenizers import Tokenizer

    from brain3.block_lm import Brain3BlockLM, BlockLMConfig
    from brain3.dialogue_preference import load_dialogue_checkpoint

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    state, stage = load_dialogue_checkpoint(args.checkpoint)
    model = Brain3BlockLM(BlockLMConfig(**state["config"]))
    model.load_state_dict(state["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    rows = []
    for line in args.tasks.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
        if len(rows) >= int(args.limit):
            break

    depth_ce = {tick: [] for tick in range(1, int(args.max_ticks) + 1)}
    accuracy_thought = 0
    accuracy_dense = 0
    best_depths: list[int] = []
    depth_ce_tasks: list[list[float]] = []
    samples = []
    for row in rows:
        ids, anchors = reasoning_example(tokenizer, row)
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        answer = str(row.get("answer") or "").strip()
        # 1) forced-depth CE（ticks 从 1 开始：reasoning_logits 要求正拍数，
        #    ticks=1 就是"第 0 拍读出"）
        per_task = []
        with torch.no_grad():
            for ticks in range(1, int(args.max_ticks) + 1):
                output = model.reasoning_logits(
                    tokens, anchors=anchors, ticks=ticks, collect_depths=False,
                    learning_stage=stage)
                logits = output["logits"].reshape(-1, output["logits"].shape[-1])
                targets = tokens[:, 1:][:, anchors].reshape(-1)
                ce = float(torch.nn.functional.cross_entropy(
                    logits.float(), targets))
                depth_ce[ticks].append(ce)
                per_task.append(ce)
        best_depths.append(int(min(range(1, int(args.max_ticks) + 1),
                                   key=lambda tick: per_task[tick - 1])))
        depth_ce_tasks.append(per_task)

        # 2) generation via the thought path. When the checkpoint has a stop
        #    head, the readout depth is the first tick whose stop logit crosses
        #    0.5 (the decision head the stage trains); otherwise fall back to the
        #    forced best depth. First-token EOS is banned (it otherwise stops
        #    before answering).
        prompt_ids = ids[:anchors[0]]
        generated = list(prompt_ids)
        for step in range(16):
            input_tokens = torch.tensor([generated], dtype=torch.long, device=device)
            with torch.no_grad():
                output = model.reasoning_logits(
                    input_tokens, anchors=[len(generated) - 1],
                    ticks=int(args.max_ticks), collect_depths=True,
                    return_action_logits=True, learning_stage=stage)
            depths = output.get("depth_logits") or []
            self_series = output.get("self_logits")
            stop = None if self_series is None else self_series[..., 0]
            chosen = int(args.gen_ticks)
            if stop is not None and len(stop) and len(depths) == len(stop) + 1:
                probabilities = torch.sigmoid(stop.reshape(len(stop), -1)[:, 0])
                hit = (probabilities >= 0.5).nonzero()
                tick_choice = int(hit[0]) + 1 if len(hit) else int(args.max_ticks)
                chosen = min(tick_choice, len(depths) - 1)
            logits = depths[chosen].reshape(-1, depths[chosen].shape[-1])[-1]
            logits = logits.float().clone()
            if step == 0:
                logits[4] = float("-inf")
            next_id = int(logits.argmax())
            if next_id == 4:
                break
            generated.append(next_id)
        reply = tokenizer.decode(generated[len(prompt_ids):])
        if answer and "".join(answer.split()) in "".join(reply.split()):
            accuracy_thought += 1
        # 3) 0-tick dense control
        from run_dialogue_eval import decode_reply

        dense_prompt = ids[:anchors[0]]
        dense_reply = decode_reply(model, tokenizer, dense_prompt,
                                   max_new_tokens=16, device=device)
        if answer and "".join(answer.split()) in "".join(dense_reply.split()):
            accuracy_dense += 1
        if len(samples) < 8:
            samples.append({"family": row.get("family"), "answer": answer,
                            "thought_reply": reply[:48],
                            "dense_reply": dense_reply[:48]})

    total = len(rows)
    # "拒绝接受率"：深拍相对早拍 best 的过思考守卫会拒绝多少 (task, depth) 组合。
    tolerance = 0.10
    rejected = 0
    considered = 0
    accepted_tasks = 0
    for per_task in depth_ce_tasks:
        shallow = per_task[:min(3, len(per_task))]
        early_best = min(shallow)
        task_rejected = False
        for depth, value in enumerate(per_task):
            if depth < 3:
                continue
            considered += 1
            if value > early_best + tolerance:
                rejected += 1
                task_rejected = True
        if any(value < early_best for value in per_task[3:]):
            accepted_tasks += 1
    report = {
        "checkpoint": str(args.checkpoint),
        "total": total,
        "forced_depth_ce": {str(tick): round(sum(values) / max(1, len(values)), 4)
                            for tick, values in depth_ce.items() if values},
        "best_depth_histogram": dict(sorted(Counter(best_depths).items())),
        "mean_best_depth": round(sum(best_depths) / max(1, len(best_depths)), 2),
        "reject_rate": round(rejected / max(1, considered), 4),
        "deep_accept_rate": round(accepted_tasks / max(1, total), 4),
        "accuracy_thought": round(accuracy_thought / max(1, total), 4),
        "accuracy_dense": round(accuracy_dense / max(1, total), 4),
        "samples": samples,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
