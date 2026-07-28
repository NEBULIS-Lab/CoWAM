from __future__ import annotations

import pytest

from cowam.baselines.static_collision import (
    StaticCollisionResult,
    is_dangerous_static_pair,
    select_first_collision_free,
)


def test_static_collision_scope_matches_coordination_collision_scope() -> None:
    assert is_dangerous_static_pair("fl_link4", "fr_link2")
    assert is_dangerous_static_pair("fl_link4", "table")
    assert is_dangerous_static_pair("wall", "fr_link2")
    assert is_dangerous_static_pair("fl_link2", "fl_link4")
    assert not is_dangerous_static_pair("fl_link4", "box")
    assert not is_dangerous_static_pair("wheel", "ground")


def _result(candidate_id: str, collision_free: bool) -> StaticCollisionResult:
    return StaticCollisionResult(candidate_id, collision_free, None, None, (), 4)


def test_static_selector_preserves_policy_order_and_skips_collisions() -> None:
    selected, payload = select_first_collision_free(
        ("top1", "second", "third"),
        (_result("top1", False), _result("second", True), _result("third", True)),
    )
    assert selected == "second"
    assert payload["reason"] == "first_static_collision_free_in_policy_order"
    assert not payload["fallback_used"]


def test_static_selector_falls_back_and_rejects_mismatched_results() -> None:
    selected, payload = select_first_collision_free(
        ("top1", "second"),
        (_result("top1", False), _result("second", False)),
    )
    assert selected is None
    assert payload["fallback_used"]
    with pytest.raises(ValueError, match="exactly match"):
        select_first_collision_free(("top1", "second"), (_result("top1", True),))
