"""多巴胺式奖励预测误差训练（文本域、可验证任务）。

先由同一个连续运行时说出候选（贪心 + 采样），用确定性检查器给候选打分，
再对正确候选做 CE、对错误候选做 unlikelihood、用自检通道做价值校准。
候选生成和评分都走 Runtime 的同一条观察→回忆→思考→说话/教师强制路径，
这里只有损失聚合，没有第二套解码或前向。
"""
from __future__ import annotations

import random
from typing import Any

import torch

EOS_ID = 4


def normalize_text(text: str) -> str:
    """Deterministic comparison form for verified answers (environment truth)."""
    return "".join(char for char in str(text)
                   if char not in " \t\r\n，。！？、；：\"'‘’“”（）()【】[]…—-,.!?;:")


def verify_answer(task: dict[str, Any], reply: str) -> bool:
    """Environment feedback only (the deterministic ground truth of a task)."""
    answer = normalize_text(str(task.get("answer") or ""))
    if not answer:
        return False
    return answer in normalize_text(reply)


def reward_step(runtime, task: dict[str, Any], rng: random.Random, *,
                device: str, amp: str = "off", stage=None,
                candidates: int = 2, max_new: int = 16,
                unlikelihood_weight: float = 0.3,
                critic_weight: float = 0.2) -> tuple[torch.Tensor, dict[str, Any]]:
    """One reward-prediction-error update through the one runtime loop."""
    from .dialogue_training import _training_autocast
    from .reasoning_training import ANSWER_CUE

    prompt_text = f"{task['prompt']}\n{ANSWER_CUE}"
    generator = torch.Generator(device="cpu").manual_seed(
        int(rng.random() * 1_000_000))
    runtime.reset_thought()
    runtime.unbind_memory()
    outcomes = []
    for index in range(max(1, int(candidates))):
        temperature = 0.0 if index == 0 else 0.8
        reply = runtime.say_turn(
            prompt_text, session_id="reward", temperature=temperature,
            generator=generator, max_new_tokens=int(max_new)).reply
        outcomes.append((reply, verify_answer(task, reply)))
    # Cold start has no successful samples: without a positive anchor every
    # reward step would be pure punishment. The teacher answer is environment
    # data (not a second model), so it is always included as the positive.
    teacher_reply = str(task.get("answer") or "")
    if teacher_reply:
        outcomes.append((teacher_reply, True))

    stats = {"candidates": max(0, len(outcomes) - 1),
             "teacher_positive": bool(teacher_reply),
             "rewards": [int(passed) for _, passed in outcomes]}
    correct = [reply for reply, passed in outcomes if passed]
    wrong = [reply for reply, passed in outcomes if not passed]

    def _loss_for(reply: str, label: float) -> torch.Tensor | None:
        reply_ids = list(runtime.tokenizer.encode(reply).ids)
        if not reply_ids:
            return None
        runtime.reset_thought()
        runtime.unbind_memory()
        with _training_autocast(amp, device):
            data = runtime.teacher_forced(prompt_text, reply,
                                          session_id="reward")
            logits = data["logits"]
            target = data["target"]
            per_token = torch.nn.functional.cross_entropy(
                logits, target, reduction="none")
            if label > 0:
                token_loss = per_token.mean()
            else:
                probabilities = torch.softmax(logits, dim=-1)
                picked = probabilities.gather(
                    1, target.unsqueeze(-1)).squeeze(-1)
                token_loss = -torch.log(
                    (1.0 - picked).clamp_min(1e-6)).mean()
                token_loss = float(unlikelihood_weight) * token_loss
            self_series = data["self_series"]
            self_check = 0.5
            if self_series is not None:
                self_check = float(torch.sigmoid(self_series[-1][..., 1]).mean())
            # Credit assignment: a correct answer the model was unsure about
            # teaches more; a wrong answer it was confident about is punished
            # harder. Self-check is the value estimate, the verifier the reward.
            if label > 0:
                token_loss = token_loss * (1.0 + (1.0 - self_check))
            else:
                token_loss = token_loss * (1.0 + self_check)
            if critic_weight and self_series is not None:
                critic_logit = self_series[-1][..., 1].reshape(-1).float()
                labels = torch.full_like(critic_logit, float(label))
                token_loss = token_loss + float(critic_weight) * \
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        critic_logit, labels)
        return token_loss

    total = 0.0
    used = 0
    for reply, label in ([(item, 1.0) for item in correct]
                         + [(item, 0.0) for item in wrong]):
        piece = _loss_for(reply, label)
        if piece is None:
            continue
        # Backward per candidate: four candidate graphs retained until one
        # backward was the preflight OOM.
        piece.backward()
        total += float(piece.detach().cpu())
        used += 1
    if used == 0:
        loss = torch.zeros((), device=device)
    else:
        loss = torch.tensor(total / used, device=device)
    stats["correct"] = len(correct)
    stats["wrong"] = len(wrong)
    stats["tokens"] = sum(len(prompt_text) + len(reply)
                          for reply, _ in outcomes)
    return loss, stats
