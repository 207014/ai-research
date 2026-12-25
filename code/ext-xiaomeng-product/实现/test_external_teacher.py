"""Test external teacher system."""
import json
from pathlib import Path
import pytest
from tempfile import TemporaryDirectory

from external_teacher import ExternalTeacher, MockTeacher, TeachingTask


def test_teaching_task_frozen_and_validated():
    task = TeachingTask(
        task_id="test:123",
        task_type="concept_intro",
        objective="学习概念",
        content="这是教学内容",
        metadata={"key": "value"}
    )
    assert task.task_id == "test:123"
    assert task.metadata["key"] == "value"
    
    with pytest.raises(ValueError):
        TeachingTask("", "concept_intro", "obj", "content", {})
    
    with pytest.raises(ValueError):
        TeachingTask("id", "invalid_type", "obj", "content", {})
    
    with pytest.raises(ValueError):
        TeachingTask("id", "concept_intro", "obj", "", {})


def test_teach_concept_generates_definition_and_examples():
    teacher = ExternalTeacher(MockTeacher())
    task = teacher.teach_concept("材料")
    
    assert task.task_type == "concept_intro"
    assert task.objective == "理解概念：材料"
    assert "材料" in task.content
    assert len(task.content) > 20
    assert task.metadata["concept"] == "材料"
    assert len(teacher.history()) == 1


def test_teach_paraphrase_generates_multiple_variants():
    teacher = ExternalTeacher(MockTeacher())
    tasks = teacher.teach_paraphrase("今天天气很好", count=3)
    
    assert len(tasks) == 3
    assert all(t.task_type == "paraphrase" for t in tasks)
    assert all(t.metadata["original"] == "今天天气很好" for t in tasks)
    assert all(t.metadata["total"] == 3 for t in tasks)
    assert [t.metadata["index"] for t in tasks] == [1, 2, 3]
    assert len(teacher.history()) == 3


def test_teach_causal_story_has_topic_and_steps():
    teacher = ExternalTeacher(MockTeacher())
    task = teacher.teach_causal_story("学习新技术", steps=5)
    
    assert task.task_type == "causal_story"
    assert task.objective == "学习因果关系：学习新技术"
    assert task.metadata["topic"] == "学习新技术"
    assert task.metadata["steps"] == 5
    assert len(task.content) > 30


def test_teach_qa_pair_contains_question_and_context():
    teacher = ExternalTeacher(MockTeacher())
    task = teacher.teach_qa_pair("什么是好工具？", context="工匠的故事")
    
    assert task.task_type == "qa_pair"
    assert task.metadata["question"] == "什么是好工具？"
    assert task.metadata["context"] == "工匠的故事"
    assert len(task.content) > 10


def test_correct_error_has_all_three_parts():
    teacher = ExternalTeacher(MockTeacher())
    task = teacher.correct_error("材料是钢铁", "钢铁是一种材料", "材料是类别，钢铁是实例")
    
    assert task.task_type == "correction"
    assert "材料是钢铁" in task.content
    assert "钢铁是一种材料" in task.content
    assert "材料是类别" in task.content


def test_teach_entity_consistency_maintains_attributes():
    teacher = ExternalTeacher(MockTeacher())
    task = teacher.teach_entity_consistency("小明", {"年龄": "10岁", "职业": "学生"})
    
    assert task.task_type == "entity_consistency"
    assert task.metadata["entity"] == "小明"
    assert task.metadata["attributes"]["年龄"] == "10岁"
    assert "小明" in task.content


def test_history_preserves_order_and_save_curriculum():
    teacher = ExternalTeacher(MockTeacher())
    teacher.teach_concept("概念A")
    teacher.teach_paraphrase("句子B", count=2)
    teacher.teach_causal_story("故事C")
    
    history = teacher.history()
    assert len(history) == 4  # 1 concept + 2 paraphrases + 1 story
    assert history[0].task_type == "concept_intro"
    assert history[1].task_type == "paraphrase"
    assert history[2].task_type == "paraphrase"
    assert history[3].task_type == "causal_story"
    
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "curriculum.json"
        teacher.save_curriculum(path)
        data = json.loads(path.read_text(encoding='utf-8'))
        assert data["task_count"] == 4
        assert len(data["tasks"]) == 4
        assert data["tasks"][0]["objective"] == "理解概念：概念A"


def test_mock_teacher_returns_different_content_per_prompt():
    mock = MockTeacher()
    
    concept = mock("请用简单的中文解释这个概念：材料", {})
    assert "材料" in concept and "制造" in concept
    
    paraphrase = mock("请把下面这句话用3种不同的方式表达：今天天气很好", {})
    assert "天气" in paraphrase
    
    story = mock("请写一个关于技术的短故事", {})
    assert "工匠" in story or "技术" in story
