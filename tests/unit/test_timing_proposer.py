import numpy as np
import pytest

from cowam.evaluation.ivji import component_source_ids
from cowam.proposers import compose_handover_release_quartet, compose_timing_quartet
from cowam.schemas import JointActionCandidate


def _source_candidate() -> JointActionCandidate:
    actions = np.arange(5 * 14, dtype=np.float32).reshape(5, 14)
    return JointActionCandidate.from_sequence(
        "source",
        actions,
        generation_seed=7,
    )


def test_timing_quartet_delays_agents_and_shares_component_provenance() -> None:
    source = _source_candidate()
    initial = tuple(float(-index) for index in range(14))

    quartet = compose_timing_quartet(
        source,
        initial_state=initial,
        delay_steps=2,
    )

    baseline, both, left_only, right_only = quartet.candidates
    baseline_actions = np.asarray(baseline.actions)
    both_actions = np.asarray(both.actions)
    left_actions = np.asarray(left_only.actions)
    right_actions = np.asarray(right_only.actions)
    assert np.array_equal(baseline_actions, np.asarray(source.actions))
    assert np.array_equal(
        left_actions[:2, :7],
        np.broadcast_to(np.asarray(initial)[:7], (2, 7)),
    )
    assert np.array_equal(left_actions[2:, :7], baseline_actions[:-2, :7])
    assert np.array_equal(left_actions[:, 7:], baseline_actions[:, 7:])
    assert np.array_equal(right_actions[:, :7], baseline_actions[:, :7])
    assert np.array_equal(
        right_actions[:2, 7:],
        np.broadcast_to(np.asarray(initial)[7:], (2, 7)),
    )
    assert np.array_equal(both_actions[:, :7], left_actions[:, :7])
    assert np.array_equal(both_actions[:, 7:], right_actions[:, 7:])

    baseline_sources = component_source_ids(baseline)
    both_sources = component_source_ids(both)
    left_sources = component_source_ids(left_only)
    right_sources = component_source_ids(right_only)
    assert left_sources["left"] == both_sources["left"]
    assert left_sources["right"] == baseline_sources["right"]
    assert right_sources["left"] == baseline_sources["left"]
    assert right_sources["right"] == both_sources["right"]
    assert quartet.manifest()["synthetic"] is True


def test_timing_quartet_validates_delay() -> None:
    source = _source_candidate()
    with pytest.raises(ValueError, match="delay_steps"):
        compose_timing_quartet(source, initial_state=(0.0,) * 14, delay_steps=0)
    with pytest.raises(ValueError, match="horizon"):
        compose_timing_quartet(source, initial_state=(0.0,) * 14, delay_steps=5)


def test_handover_release_quartet_is_exact_factorial() -> None:
    source = _source_candidate()
    initial = tuple(float(-index) for index in range(14))

    quartet = compose_handover_release_quartet(
        source,
        initial_state=initial,
        receiver_delay_steps=2,
        sender_release_step=3,
        sender_release_target=1.0,
    )

    baseline, mismatch, sender_only, receiver_only = quartet.candidates
    baseline_actions = np.asarray(baseline.actions)
    mismatch_actions = np.asarray(mismatch.actions)
    sender_actions = np.asarray(sender_only.actions)
    receiver_actions = np.asarray(receiver_only.actions)
    assert np.array_equal(baseline_actions, np.asarray(source.actions))
    assert np.array_equal(sender_actions[:3, 6], baseline_actions[:3, 6])
    assert np.array_equal(sender_actions[3:, 6], np.ones(2))
    assert np.array_equal(sender_actions[:, 7:], baseline_actions[:, 7:])
    assert np.array_equal(receiver_actions[:, :7], baseline_actions[:, :7])
    assert np.array_equal(
        receiver_actions[:2, 7:],
        np.broadcast_to(np.asarray(initial)[7:], (2, 7)),
    )
    assert np.array_equal(receiver_actions[2:, 7:], baseline_actions[:-2, 7:])
    assert np.array_equal(mismatch_actions[:, :7], sender_actions[:, :7])
    assert np.array_equal(mismatch_actions[:, 7:], receiver_actions[:, 7:])

    sources = [component_source_ids(candidate) for candidate in quartet.candidates]
    assert sources[1]["left"] == sources[2]["left"]
    assert sources[1]["right"] == sources[3]["right"]
    assert sources[0]["left"] == sources[3]["left"]
    assert sources[0]["right"] == sources[2]["right"]
    assert quartet.manifest()["policy_baseline_retained"] is True
    assert quartet.manifest()["synthetic"] is True


def test_handover_release_quartet_validates_controls() -> None:
    source = _source_candidate()
    with pytest.raises(ValueError, match="receiver_delay_steps"):
        compose_handover_release_quartet(
            source,
            initial_state=(0.0,) * 14,
            receiver_delay_steps=0,
            sender_release_step=1,
        )
    with pytest.raises(ValueError, match="sender_release_step"):
        compose_handover_release_quartet(
            source,
            initial_state=(0.0,) * 14,
            receiver_delay_steps=1,
            sender_release_step=5,
        )
