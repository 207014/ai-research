"""A formal update may not desynchronize the single design and project table."""
from brain3.architecture_guard import check

def test_single_design_and_project_table_are_synchronized():
    check()
