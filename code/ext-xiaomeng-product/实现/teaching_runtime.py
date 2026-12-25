"""Teaching runtime: feeds structured teaching materials to the subject.

The teacher generates text → TextSense → SubjectEvent → graph growth.
After teaching, the teacher is CLOSED and the subject is tested on unseen materials.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from external_teacher import ExternalTeacher, TeachingTask
from subject_reading_runtime import SubjectReadingRuntime
from text_sense import TextDocument
from integrated_subject import IntegratedSubject


@dataclass
class TeachingSession:
    """A complete teaching session with pre/post assessment."""
    
    session_id: str
    subject_id: str
    curriculum: list[TeachingTask]
    pre_assessment: dict[str, Any]
    post_assessment: dict[str, Any]
    learning_metrics: dict[str, Any]
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "subject_id": self.subject_id,
            "curriculum_count": len(self.curriculum),
            "curriculum_types": {
                task_type: sum(1 for t in self.curriculum if t.task_type == task_type)
                for task_type in set(t.task_type for t in self.curriculum)
            },
            "pre_assessment": self.pre_assessment,
            "post_assessment": self.post_assessment,
            "learning_metrics": self.learning_metrics,
        }


class TeachingRuntime:
    """Manages a teaching session: curriculum → learning → assessment."""
    
    def __init__(self, subject: IntegratedSubject, teacher: ExternalTeacher):
        self.subject = subject
        self.teacher = teacher
        self._session_id: Optional[str] = None
        self._pre_assessment: Optional[dict[str, Any]] = None
    
    def start_session(self) -> str:
        """Start a new teaching session and capture baseline."""
        if self._session_id is not None:
            raise RuntimeError("teaching session already active")
        
        self._session_id = hashlib.sha256(
            f"{self.subject.subject_id}:{self.subject.revision}".encode()
        ).hexdigest()[:16]
        
        # Baseline: graph nodes, episodes, memory count
        growth = self.subject.organs.get("language_growth")
        graph = self.subject.organs.get("neural_graph")
        
        self._pre_assessment = {
            "subject_revision": self.subject.revision,
            "graph_nodes": len(graph.graph.nodes) if graph else 0,
            "graph_edges": len(graph.graph.edges) if graph else 0,
            "language_candidates": len(growth.engine.candidates) if growth else 0,
            "language_episodes": growth.engine.counts.get("accepted_episodes", 0) if growth else 0,
        }
        
        return self._session_id
    
    def teach_task(self, task: TeachingTask, *, chunk_size: int = 1) -> dict[str, Any]:
        """Feed one teaching task to the subject via TextSense."""
        if self._session_id is None:
            raise RuntimeError("no active teaching session")
        
        # Create a text document from the task content
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.txt', 
                               delete=False) as tmp:
            tmp.write(task.content)
            tmp.flush()
            doc_path = Path(tmp.name)
        
        try:
            # Feed through TextSense → SubjectEvent → graph growth
            runtime = SubjectReadingRuntime(self.subject, chunk_size=chunk_size)
            content_sha256 = hashlib.sha256(task.content.encode("utf-8")).hexdigest()
            stream_id = hashlib.sha256(
                ("teaching-stream-v1\\0" + content_sha256).encode("utf-8")
            ).hexdigest()
            result = runtime.read(doc_path, stream_id=stream_id)
            growth = self.subject.organs.get("language_growth")
            if result.status == "COMPLETED" and growth is not None:
                # Task completion, not delivery chunking, closes the semantic episode.
                growth.reset_episode(subject_id=self.subject.subject_id,
                                     subject_revision=self.subject.revision)
            return {
                "task_id": task.task_id,
                "task_type": task.task_type,
                "objective": task.objective,
                "char_count": len(task.content),
                "events": len(result.events),
                "subject_revision": self.subject.revision,
                "new_candidates": len(growth.engine.candidates) if growth else 0,
                "status": result.status,
            }
        finally:
            doc_path.unlink(missing_ok=True)
    
    def teach_curriculum(self, tasks: list[TeachingTask], *, 
                        chunk_size: int = 1) -> list[dict[str, Any]]:
        """Teach a sequence of tasks."""
        return [self.teach_task(task, chunk_size=chunk_size) for task in tasks]
    
    def assess(self, test_prompts: list[str], *, 
               generate_fn: Optional[Callable[[str], str]] = None) -> dict[str, Any]:
        """Assess subject's understanding on unseen prompts.
        
        If generate_fn is provided, it uses the subject's expression capability.
        Otherwise, it checks graph structure and memory only.
        """
        if self._session_id is None:
            raise RuntimeError("no active teaching session")
        
        growth = self.subject.organs.get("language_growth")
        graph = self.subject.organs.get("neural_graph")
        
        assessment = {
            "subject_revision": self.subject.revision,
            "graph_nodes": len(graph.graph.nodes) if graph else 0,
            "graph_edges": len(graph.graph.edges) if graph else 0,
            "language_candidates": len(growth.engine.candidates) if growth else 0,
            "language_episodes": growth.engine.counts.get("accepted_episodes", 0) if growth else 0,
            "test_prompts": test_prompts,
        }
        
        if generate_fn:
            outputs = {}
            for prompt in test_prompts:
                try:
                    output = generate_fn(prompt)
                    outputs[prompt] = output if output else "[abstain]"
                except Exception as e:
                    outputs[prompt] = f"[error: {e}]"
            assessment["generated_outputs"] = outputs
        
        return assessment
    
    def end_session(self, post_assessment: dict[str, Any]) -> TeachingSession:
        """End the session and compute learning metrics."""
        if self._session_id is None:
            raise RuntimeError("no active teaching session")
        if self._pre_assessment is None:
            raise RuntimeError("pre-assessment is missing")
        
        pre = self._pre_assessment
        post = post_assessment
        
        metrics = {
            "revision_delta": post["subject_revision"] - pre["subject_revision"],
            "nodes_added": post["graph_nodes"] - pre["graph_nodes"],
            "edges_added": post["graph_edges"] - pre["graph_edges"],
            "candidates_added": post["language_candidates"] - pre["language_candidates"],
            "episodes_added": post["language_episodes"] - pre["language_episodes"],
        }
        
        session = TeachingSession(
            session_id=self._session_id,
            subject_id=self.subject.subject_id,
            curriculum=list(self.teacher.history()),
            pre_assessment=pre,
            post_assessment=post,
            learning_metrics=metrics,
        )
        
        self._session_id = None
        self._pre_assessment = None
        
        return session
    
    def save_session(self, session: TeachingSession, path: Path | str) -> None:
        """Save the complete teaching session record."""
        data = session.to_dict()
        data["curriculum_tasks"] = [
            {
                "task_id": task.task_id,
                "task_type": task.task_type,
                "objective": task.objective,
                "content": task.content,
                "metadata": task.metadata,
            }
            for task in session.curriculum
        ]
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2),
                             encoding='utf-8')


__all__ = ["TeachingSession", "TeachingRuntime"]
