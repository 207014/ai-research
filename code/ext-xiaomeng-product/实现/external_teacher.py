"""External teacher system: generates structured teaching materials.

The teacher is NOT part of the subject's brain. It generates text that becomes
external experience, just like reading a book or hearing a conversation.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence


@dataclass(frozen=True)
class TeachingTask:
    """A structured teaching task with explicit learning objectives."""
    
    task_id: str
    task_type: str  # concept_intro, paraphrase, causal_story, qa_pair, correction
    objective: str  # what the subject should learn
    content: str    # the actual teaching text
    metadata: dict[str, Any]
    
    def __post_init__(self):
        if not self.task_id or not isinstance(self.task_id, str):
            raise ValueError("task_id must be non-empty string")
        if self.task_type not in {
            "concept_intro", "paraphrase", "causal_story", "qa_pair", 
            "correction", "entity_consistency", "temporal_sequence"
        }:
            raise ValueError(f"unsupported task_type: {self.task_type}")
        if not self.content or not isinstance(self.content, str):
            raise ValueError("content must be non-empty string")
        object.__setattr__(self, "metadata", dict(self.metadata or {}))


class ExternalTeacher:
    """Generates structured teaching materials via external LLM."""
    
    def __init__(self, generator: Callable[[str, dict], str]):
        """
        Args:
            generator: function(prompt, config) -> str that calls external LLM
        """
        self._generator = generator
        self._history: list[TeachingTask] = []
    
    def teach_concept(self, concept: str, *, context: str = "") -> TeachingTask:
        """Generate a concept introduction with definition and examples."""
        prompt = f"""请用简单的中文解释这个概念：{concept}

要求：
1. 先给一句话定义
2. 再举2-3个具体例子
3. 总共不超过150字
4. 只输出解释文本，不要标题和格式符号

{f"背景：{context}" if context else ""}"""
        
        content = self._generator(prompt, {"temperature": 0.7, "max_tokens": 200})
        task = TeachingTask(
            task_id=self._make_id("concept", concept),
            task_type="concept_intro",
            objective=f"理解概念：{concept}",
            content=content.strip(),
            metadata={"concept": concept, "context": context}
        )
        self._history.append(task)
        return task
    
    def teach_paraphrase(self, original: str, count: int = 3) -> list[TeachingTask]:
        """Generate multiple paraphrases of the same meaning."""
        prompt = f"""请把下面这句话用{count}种不同的方式表达，保持意思完全相同：

原句：{original}

要求：
1. 每种改写一行
2. 只改变表达方式，不改变核心意思
3. 不要编号，不要解释"""
        
        content = self._generator(prompt, {"temperature": 0.8, "max_tokens": 300})
        lines = [line.strip() for line in content.strip().split('\n') 
                 if line.strip() and not line.strip().startswith(('1.', '2.', '3.'))]
        
        tasks = []
        for idx, paraphrase in enumerate(lines[:count], 1):
            task = TeachingTask(
                task_id=self._make_id("paraphrase", f"{original}_{idx}"),
                task_type="paraphrase",
                objective=f"识别改写：{original}",
                content=paraphrase,
                metadata={"original": original, "index": idx, "total": count}
            )
            tasks.append(task)
            self._history.append(task)
        
        return tasks
    
    def teach_causal_story(self, topic: str, steps: int = 5) -> TeachingTask:
        """Generate a causal story with clear temporal and causal relations."""
        prompt = f"""请写一个关于"{topic}"的短故事，要求：

1. 包含{steps}个明确的因果步骤
2. 每个步骤的结果成为下一步骤的原因
3. 人物、时间、地点要前后一致
4. 总共不超过200字
5. 只输出故事正文，不要标题"""
        
        content = self._generator(prompt, {"temperature": 0.7, "max_tokens": 300})
        task = TeachingTask(
            task_id=self._make_id("story", topic),
            task_type="causal_story",
            objective=f"学习因果关系：{topic}",
            content=content.strip(),
            metadata={"topic": topic, "steps": steps}
        )
        self._history.append(task)
        return task
    
    def teach_qa_pair(self, question: str, *, context: str = "") -> TeachingTask:
        """Generate a question-answer pair with explicit reasoning."""
        prompt = f"""请回答这个问题：{question}

{f"背景：{context}" if context else ""}

要求：
1. 先直接回答（一句话）
2. 再简要解释为什么（2-3句）
3. 总共不超过100字
4. 只输出回答，不要重复问题"""
        
        content = self._generator(prompt, {"temperature": 0.7, "max_tokens": 150})
        task = TeachingTask(
            task_id=self._make_id("qa", question),
            task_type="qa_pair",
            objective=f"回答问题：{question}",
            content=content.strip(),
            metadata={"question": question, "context": context}
        )
        self._history.append(task)
        return task
    
    def correct_error(self, wrong: str, correct: str, explanation: str) -> TeachingTask:
        """Generate a correction with explanation."""
        content = f"错误：{wrong}\n正确：{correct}\n原因：{explanation}"
        task = TeachingTask(
            task_id=self._make_id("correction", wrong),
            task_type="correction",
            objective=f"纠正错误：{wrong}",
            content=content,
            metadata={"wrong": wrong, "correct": correct, "explanation": explanation}
        )
        self._history.append(task)
        return task
    
    def teach_entity_consistency(self, entity: str, attributes: dict[str, str]) -> TeachingTask:
        """Generate a story maintaining entity consistency."""
        attr_text = "，".join(f"{k}是{v}" for k, v in attributes.items())
        prompt = f"""请写一个关于{entity}的短段落，要求：

1. {entity}的{attr_text}
2. 在整个段落中这些属性保持一致
3. 用3-5句话描述{entity}做的事情
4. 总共不超过120字"""
        
        content = self._generator(prompt, {"temperature": 0.7, "max_tokens": 200})
        task = TeachingTask(
            task_id=self._make_id("entity", entity),
            task_type="entity_consistency",
            objective=f"保持实体一致：{entity}",
            content=content.strip(),
            metadata={"entity": entity, "attributes": attributes}
        )
        self._history.append(task)
        return task
    
    def _make_id(self, prefix: str, content: str) -> str:
        digest = hashlib.sha256(content.encode('utf-8')).hexdigest()[:16]
        return f"{prefix}:{digest}"
    
    def history(self) -> list[TeachingTask]:
        """Return all generated teaching tasks."""
        return list(self._history)
    
    def save_curriculum(self, path: Path | str) -> None:
        """Save the teaching history as a curriculum."""
        data = {
            "task_count": len(self._history),
            "tasks": [
                {
                    "task_id": task.task_id,
                    "task_type": task.task_type,
                    "objective": task.objective,
                    "content": task.content,
                    "metadata": task.metadata,
                }
                for task in self._history
            ]
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), 
                             encoding='utf-8')


class MockTeacher:
    """Mock teacher for testing without external LLM."""
    
    def __call__(self, prompt: str, config: dict) -> str:
        if "解释这个概念" in prompt:
            if "材料" in prompt:
                return "材料是指用来制造物品的物质。例如：钢铁是制造工具的材料，木头是制造家具的材料，布料是制作衣服的材料。"
            return "这是一个概念的解释。它包含定义和例子。"
        
        if "用" in prompt and "种不同的方式表达" in prompt:
            if "今天天气很好" in prompt:
                return "今天的天气不错\n今日天气晴朗\n今天是个好天气"
            return "这是改写1\n这是改写2\n这是改写3"
        
        if "写一个关于" in prompt and "短故事" in prompt:
            return "从前有个工匠。他学习了新技术。因此他做出了更好的工具。人们很喜欢这些工具。于是他的生意越来越好。"
        
        if "回答这个问题" in prompt:
            return "答案是肯定的。因为这符合常识和逻辑。"
        
        if "写一个关于" in prompt and "短段落" in prompt:
            return "小明是一个学生，他今年10岁。小明喜欢读书。有一天，小明去了图书馆。他借了一本有趣的书。"
        
        return "这是教师生成的文本。"


__all__ = ["TeachingTask", "ExternalTeacher", "MockTeacher"]
