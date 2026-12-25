"""Test helpers for the H3 hot/cold settled ledger format (SPEC §26.1).

The journaled state and the live Runtime carry hot records/evaluations plus a
settled descriptor (tail + cold chain). These helpers materialize the full
logical tables so white-box tests can inspect, count or tamper with them exactly
as before the split; restore still validates the full logical state.
"""

from mind_seed.history import EMPTY_SETTLED
from mind_seed.ledger import full_evaluations, full_records


def flatten_settled(state):
    """Materialize cold settled items into the hot tables and clear the cold
    chain of a journaled state dict, so a test can tamper with state['records']
    / state['evaluations'] and restore still validates the full logical state."""
    state["records"] = full_records(state)
    state["evaluations"] = full_evaluations(state)
    state["settled"] = {**EMPTY_SETTLED, "index": None, "tail": []}
    return state


def flatten_runtime(runtime):
    """Same, for a live Runtime: move settled items into the hot dicts so a test
    can tamper with runtime._records / runtime._evaluations directly."""
    state = runtime._state_view()
    runtime._records = full_records(state)
    runtime._evaluations = full_evaluations(state)
    runtime._settled = {**EMPTY_SETTLED, "index": None, "tail": []}