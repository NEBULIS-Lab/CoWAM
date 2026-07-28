from __future__ import annotations

import numpy as np
import pytest

from cowam.proposers import compose_event_diverse_pool
from cowam.schemas import JointActionCandidate


def _draw(index: int, *, with_events: bool = True) -> JointActionCandidate:
    actions = np.zeros((12, 14), dtype=np.float32)
    actions[:, :6] = np.linspace(0.0, 0.4 + 0.05 * index, 12)[:, None]
    actions[:, 7:13] = np.linspace(0.0, -0.3 - 0.05 * index, 12)[:, None]
    actions[:, 6] = 1.0
    actions[:, 13] = 1.0
    if with_events:
        actions[4 + index :, 6] = 0.0
        actions[8 - index :, 13] = 0.0
    return JointActionCandidate.from_sequence(
        f"fastwam-seed-{index}",
        actions,
        generation_seed=index,
        metadata={"proposer": "fastwam", "candidate_index": index},
    )


def test_event_diverse_pool_is_deterministic_and_retains_exact_top1() -> None:
    draws = tuple(_draw(index) for index in range(4))
    kwargs = {
        "initial_state": (0.0,) * 6 + (1.0,) + (0.0,) * 6 + (1.0,),
        "count": 8,
        "natural_quota": 3,
        "event_offsets": (-2, 2),
        "phase_offsets": (-1, 1),
    }

    first = compose_event_diverse_pool(draws, **kwargs)
    second = compose_event_diverse_pool(draws, **kwargs)

    assert first.selected_candidates[0] is draws[0]
    assert first.selected_catalog_indices[0] == 0
    assert len(first.selected_candidates) == 8
    assert len(first.catalog_candidates) > len(draws)
    assert [item.candidate_id for item in first.selected_candidates] == [
        item.candidate_id for item in second.selected_candidates
    ]
    assert np.array_equal(
        np.asarray([item.actions for item in first.selected_candidates]),
        np.asarray([item.actions for item in second.selected_candidates]),
    )
    manifest = first.manifest()
    assert manifest["oracle_free"] is True
    assert manifest["natural_fastwam_only"] is False
    assert manifest["natural_environment_eligible"] is True
    assert manifest["policy_baseline_retained"] is True
    assert manifest["selected_origin_counts"]["natural_fastwam"] == 3
    assert manifest["selected_origin_counts"][
        "policy_derived_event_augmentation"
    ] == 5
    assert len(set(manifest["catalog_candidate_ids"])) == manifest["catalog_count"]
    assert manifest["catalog_digest_sha256"] == second.manifest()[
        "catalog_digest_sha256"
    ]


def test_event_shift_moves_gripper_transitions_and_records_provenance() -> None:
    draws = tuple(_draw(index) for index in range(2))
    pool = compose_event_diverse_pool(
        draws,
        initial_state=(0.0,) * 6 + (1.0,) + (0.0,) * 6 + (1.0,),
        count=6,
        natural_quota=2,
        event_offsets=(-2, 2),
        phase_offsets=(1,),
    )
    event_records = [
        record
        for record in pool.candidate_records
        if record["transform"] == "gripper_event_shift"
        and record["source_index"] == 0
        and record["agent"] == "left"
    ]
    assert {record["offset"] for record in event_records} == {-2, 2}
    by_offset = {
        record["offset"]: pool.catalog_candidates[record["catalog_index"]]
        for record in event_records
    }
    baseline = np.asarray(draws[0].actions)[:, 6] > 0.8
    earlier = np.asarray(by_offset[-2].actions)[:, 6] > 0.8
    later = np.asarray(by_offset[2].actions)[:, 6] > 0.8
    assert np.flatnonzero(earlier != earlier[0])[0] < np.flatnonzero(
        baseline != baseline[0]
    )[0]
    assert np.flatnonzero(later != later[0])[0] > np.flatnonzero(
        baseline != baseline[0]
    )[0]
    metadata = by_offset[-2].metadata
    assert metadata["candidate_origin"] == "policy_derived_event_augmentation"
    assert metadata["source_candidate_id"] == draws[0].candidate_id
    assert metadata["transform_agent"] == "left"


def test_phase_variants_support_states_without_gripper_events() -> None:
    draws = tuple(_draw(index, with_events=False) for index in range(3))
    pool = compose_event_diverse_pool(
        draws,
        initial_state=(0.0,) * 6 + (1.0,) + (0.0,) * 6 + (1.0,),
        count=6,
        natural_quota=2,
        event_offsets=(-2, 2),
        phase_offsets=(-1, 1),
    )

    assert len(pool.selected_candidates) == 6
    assert any(
        record["transform"] == "agent_phase_shift"
        for record in pool.candidate_records
    )
    assert not any(
        record["transform"] == "gripper_event_shift"
        for record in pool.candidate_records
    )


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"count": 1}, "at least two"),
        ({"natural_quota": 0}, "natural_quota"),
        ({"event_offsets": (0,)}, "non-zero"),
        ({"phase_offsets": (12,)}, "smaller than the horizon"),
    ],
)
def test_event_diverse_pool_rejects_invalid_protocol(
    updates: dict[str, object],
    message: str,
) -> None:
    kwargs: dict[str, object] = {
        "initial_state": (0.0,) * 6 + (1.0,) + (0.0,) * 6 + (1.0,),
        "count": 4,
        "natural_quota": 2,
        "event_offsets": (-2, 2),
        "phase_offsets": (-1, 1),
    }
    kwargs.update(updates)
    with pytest.raises(ValueError, match=message):
        compose_event_diverse_pool(tuple(_draw(index) for index in range(2)), **kwargs)
