"""Test teaching runtime."""
import json
from pathlib import Path
import pytest
from tempfile import TemporaryDirectory

from external_teacher import ExternalTeacher, MockTeacher, TeachingTask
from teaching_runtime import TeachingRuntime, TeachingSession
from subject_organ_adapters import build_language_subject


def test_teaching_session_to_dict_summarizes_curriculum():
    session = TeachingSession(
        session_id="test:123",
        subject_id="student-1",
        curriculum=[
            TeachingTask("c1", "concept_intro", "学习A", "内容A", {}),
            TeachingTask("c2", "paraphrase", "改写B", "内容B", {}),
            TeachingTask("c3", "paraphrase", "改写C", "内容C", {}),
        ],
        pre_assessment={"nodes": 0},
        post_assessment={"nodes": 5},
        learning_metrics={"nodes_added": 5},
    )
    
    data = session.to_dict()
    assert data["session_id"] == "test:123"
    assert data["curriculum_count"] == 3
    assert data["curriculum_types"] == {"concept_intro": 1, "paraphrase": 2}
    assert data["learning_metrics"]["nodes_added"] == 5


def test_start_session_captures_baseline():
    subject = build_language_subject("baseline-test", include_growth_organs=True)
    teacher = ExternalTeacher(MockTeacher())
    runtime = TeachingRuntime(subject, teacher)
    
    session_id = runtime.start_session()
    assert isinstance(session_id, str) and len(session_id) == 16
    assert runtime._pre_assessment["subject_revision"] == 0
    assert runtime._pre_assessment["graph_nodes"] == 0
    assert runtime._pre_assessment["language_candidates"] == 0
    
    with pytest.raises(RuntimeError, match="already active"):
        runtime.start_session()


def test_teach_task_feeds_content_through_textsense():
    subject = build_language_subject("teach-task-test", include_growth_organs=True)
    teacher = ExternalTeacher(MockTeacher())
    runtime = TeachingRuntime(subject, teacher)
    
    with pytest.raises(RuntimeError, match="no active"):
        task = TeachingTask("t1", "concept_intro", "学习", "甲乙丙", {})
        runtime.teach_task(task)
    
    runtime.start_session()
    task = TeachingTask("t1", "concept_intro", "学习", "甲乙丙丁戊", {})
    result = runtime.teach_task(task, chunk_size=1)
    
    assert result["task_id"] == "t1"
    assert result["task_type"] == "concept_intro"
    assert result["char_count"] == 5
    assert result["events"] == 5
    assert result["subject_revision"] == 5
    assert result["status"] == "COMPLETED"


def test_teach_curriculum_processes_multiple_tasks():
    subject = build_language_subject("curriculum-test", include_growth_organs=True)
    teacher = ExternalTeacher(MockTeacher())
    runtime = TeachingRuntime(subject, teacher)
    
    runtime.start_session()
    
    tasks = [
        TeachingTask("t1", "concept_intro", "概念A", "甲乙", {}),
        TeachingTask("t2", "paraphrase", "改写B", "丙丁", {}),
        TeachingTask("t3", "causal_story", "故事C", "戊己庚", {}),
    ]
    
    results = runtime.teach_curriculum(tasks, chunk_size=1)
    
    assert len(results) == 3
    assert [r["task_type"] for r in results] == ["concept_intro", "paraphrase", "causal_story"]
    assert [r["char_count"] for r in results] == [2, 2, 3]
    assert results[-1]["subject_revision"] == 7  # 2 + 2 + 3


def test_assess_captures_post_teaching_state():
    subject = build_language_subject("assess-test", include_growth_organs=True)
    teacher = ExternalTeacher(MockTeacher())
    runtime = TeachingRuntime(subject, teacher)
    
    runtime.start_session()
    
    # Teach some content
    task = TeachingTask("t1", "concept_intro", "学习", "甲乙丙丁戊己", {})
    runtime.teach_task(task, chunk_size=1)
    
    # Assess without generation
    assessment = runtime.assess(["测试1", "测试2"])
    assert assessment["subject_revision"] == 6
    assert assessment["graph_nodes"] >= 0
    assert assessment["language_episodes"] >= 0
    assert assessment["test_prompts"] == ["测试1", "测试2"]
    assert "generated_outputs" not in assessment


def test_assess_with_generation_function():
    subject = build_language_subject("assess-gen-test", include_growth_organs=True)
    teacher = ExternalTeacher(MockTeacher())
    runtime = TeachingRuntime(subject, teacher)
    
    runtime.start_session()
    
    def mock_generate(prompt: str) -> str:
        return f"生成:{prompt}"
    
    assessment = runtime.assess(["前缀A", "前缀B"], generate_fn=mock_generate)
    assert assessment["generated_outputs"]["前缀A"] == "生成:前缀A"
    assert assessment["generated_outputs"]["前缀B"] == "生成:前缀B"


def test_end_session_computes_learning_metrics():
    subject = build_language_subject("end-session-test", include_growth_organs=True)
    teacher = ExternalTeacher(MockTeacher())
    runtime = TeachingRuntime(subject, teacher)
    
    runtime.start_session()
    
    # Teach curriculum
    tasks = [
        teacher.teach_concept("材料"),
        *teacher.teach_paraphrase("今天天气很好", count=2),
    ]
    runtime.teach_curriculum(tasks, chunk_size=1)
    
    # Post-assessment
    post = runtime.assess([])
    session = runtime.end_session(post)
    
    assert isinstance(session.session_id, str)
    assert runtime._session_id is None  # session closed
    assert session.subject_id == "end-session-test"
    assert len(session.curriculum) == 3
    assert session.learning_metrics["revision_delta"] > 0
    assert session.learning_metrics["episodes_added"] >= 0


def test_save_session_writes_complete_record(tmp_path):
    subject = build_language_subject("save-test", include_growth_organs=True)
    teacher = ExternalTeacher(MockTeacher())
    runtime = TeachingRuntime(subject, teacher)
    
    runtime.start_session()
    task = teacher.teach_concept("概念")
    runtime.teach_task(task)
    post = runtime.assess([])
    session = runtime.end_session(post)
    
    path = tmp_path / "session.json"
    runtime.save_session(session, path)
    
    data = json.loads(path.read_text(encoding='utf-8'))
    assert data["subject_id"] == "save-test"
    assert data["curriculum_count"] == 1
    assert len(data["curriculum_tasks"]) == 1
    assert data["curriculum_tasks"][0]["task_type"] == "concept_intro"
    assert data["learning_metrics"]["revision_delta"] > 0


def test_full_teaching_cycle_increases_graph_and_episodes():
    subject = build_language_subject("full-cycle", include_growth_organs=True)
    teacher = ExternalTeacher(MockTeacher())
    runtime = TeachingRuntime(subject, teacher)
    
    session_id = runtime.start_session()
    pre = runtime._pre_assessment
    
    # Teach structured curriculum
    concept_task = teacher.teach_concept("工具")
    paraphrase_tasks = teacher.teach_paraphrase("这是一个好工具", count=3)
    story_task = teacher.teach_causal_story("制造工具")
    
    all_tasks = [concept_task, *paraphrase_tasks, story_task]
    runtime.teach_curriculum(all_tasks, chunk_size=2)
    
    post = runtime.assess([])
    session = runtime.end_session(post)
    
    # Verify learning happened
    assert session.learning_metrics["revision_delta"] > 0
    assert session.learning_metrics["episodes_added"] > 0
    assert post["subject_revision"] > pre["subject_revision"]
    assert post["language_episodes"] > pre["language_episodes"]
