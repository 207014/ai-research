"""The single design, project table and README must stay synchronized."""
from brain3.architecture_guard import check_sources


def test_single_design_and_project_table_are_synchronized() -> None:
    check_sources()
