from __future__ import annotations

import pytest

from cowam.data.decision_boundaries import evenly_spaced_boundary_indices


@pytest.mark.parametrize(
    ("boundary_count", "expected"),
    [
        (4, (0, 1, 2, 3)),
        (5, (0, 1, 3, 4)),
        (6, (0, 2, 3, 5)),
        (16, (0, 5, 10, 15)),
        (19, (0, 6, 12, 18)),
    ],
)
def test_evenly_spaced_boundary_indices_cover_first_and_last(
    boundary_count: int,
    expected: tuple[int, ...],
) -> None:
    assert evenly_spaced_boundary_indices(boundary_count) == expected


def test_evenly_spaced_boundary_indices_rejects_short_trajectory() -> None:
    with pytest.raises(ValueError, match="Cannot select"):
        evenly_spaced_boundary_indices(3)
