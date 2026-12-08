"""Hungarian matching on the spec §21 3 x 3 example: optimal 7, greedy 12."""
import numpy as np

from ptw_risk.matching.hungarian import assign, assignment_vector

COST = np.array([[1.0, 2.0, 8.0], [8.0, 5.0, 2.0], [3.0, 9.0, 9.0]])


def greedy_total(cost: np.ndarray) -> float:
    """Repeatedly take the smallest remaining entry (test reference only)."""
    cost = cost.copy()
    total = 0.0
    for _ in range(len(cost)):
        r, c = np.unravel_index(np.argmin(cost), cost.shape)
        total += cost[r, c]
        cost[r, :] = np.inf
        cost[:, c] = np.inf
    return total


def test_optimal_beats_greedy():
    rows, cols = assign(COST, max_cost=100.0)
    assert COST[rows, cols].sum() == 7.0
    assert greedy_total(COST) == 12.0


def test_rejection_and_vector():
    rows, cols = assign(COST, max_cost=2.5)  # the 3 in row 2 is rejected
    assert list(assignment_vector(3, rows, cols)) == [1, 2, -1]
    rows, cols = assign(np.zeros((0, 3)), 1.0)
    assert len(rows) == 0
