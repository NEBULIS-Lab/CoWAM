"""Deterministic, label-free selection of expert decision boundaries."""

from __future__ import annotations


def evenly_spaced_boundary_indices(
    boundary_count: int,
    *,
    selected_count: int = 4,
) -> tuple[int, ...]:
    """Select first/last and evenly spaced interior boundaries using half-up rounding."""
    if boundary_count <= 0 or selected_count <= 0:
        raise ValueError("Boundary and selected counts must be positive")
    if boundary_count < selected_count:
        raise ValueError(
            f"Cannot select {selected_count} unique boundaries from {boundary_count}"
        )
    if selected_count == 1:
        return (0,)
    denominator = selected_count - 1
    last = boundary_count - 1
    indices = tuple(
        (2 * rank * last + denominator) // (2 * denominator)
        for rank in range(selected_count)
    )
    if len(set(indices)) != selected_count:
        raise AssertionError(f"Even boundary selection produced duplicates: {indices}")
    return indices
