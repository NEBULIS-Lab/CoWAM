import numpy as np

from cowam.coordination import PilotCoordinationSpec
from cowam.evaluation.candidate_pool import evaluate_candidate_pool
from cowam.schemas import JointActionCandidate, Observation


class _BranchEnvironment:
    def __init__(self) -> None:
        self.state = np.zeros(14, dtype=np.float32)
        self.step_index = 0

    def snapshot(self) -> tuple[np.ndarray, int]:
        return self.state.copy(), self.step_index

    def restore(self, snapshot: tuple[np.ndarray, int]) -> None:
        self.state, self.step_index = snapshot[0].copy(), snapshot[1]

    def step(self, action: tuple[float, ...]) -> Observation:
        self.state = np.asarray(action, dtype=np.float32)
        self.step_index += 1
        return Observation(
            episode_id="lift-pot-decision-0",
            step=self.step_index,
            instruction="lift the pot",
            state=tuple(float(value) for value in self.state),
        )

    def get_success(self) -> bool:
        return False

    def get_contacts(self) -> tuple[()]:
        return ()

    def get_task_progress(self) -> float:
        return 0.0

    def get_agent_states(self) -> dict[str, dict[str, tuple[float, ...]]]:
        return {
            "left": {"tcp_pose": (float(self.state[0]), 0.0, 0.9, 1.0, 0.0, 0.0, 0.0)},
            "right": {"tcp_pose": (float(self.state[7]), 0.0, 0.9, 1.0, 0.0, 0.0, 0.0)},
        }

    def get_object_states(self) -> dict[str, dict[str, tuple[float, ...]]]:
        return {
            "pot": {
                "position": (0.0, 0.0, 0.75),
                "quaternion_wxyz": (1.0, 0.0, 0.0, 0.0),
            }
        }


def _candidate(candidate_id: str, value: float) -> JointActionCandidate:
    return JointActionCandidate.from_sequence(
        candidate_id,
        [[value] * 14 for _ in range(4)],
    )


def test_candidate_pool_evaluation_restores_and_builds_strict_partner_evidence() -> None:
    environment = _BranchEnvironment()
    observation = environment.step(tuple([0.0] * 14))
    initial_snapshot = environment.snapshot()
    candidates = (_candidate("static", 0.0), _candidate("moving", 0.1))
    spec = PilotCoordinationSpec(task_name="lift_pot", tracked_object_fields=("pot",))

    result = evaluate_candidate_pool(
        task="lift_pot",
        observation=observation,
        environment=environment,
        spec=spec,
        base_candidates=candidates,
    )

    assert len(result.expanded_candidates) == 4
    assert len(result.natural_outcomes) == 2
    assert len(result.recombined_outcomes) == 2
    assert result.baseline_candidate_id == "static"
    assert result.oracle_candidate_id == "moving"
    assert result.natural_outcomes[0].is_ivji
    np.testing.assert_array_equal(environment.state, initial_snapshot[0])
    assert environment.step_index == initial_snapshot[1]
