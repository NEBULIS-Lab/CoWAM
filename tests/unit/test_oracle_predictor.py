from cowam.predictors import OraclePredictor
from cowam.schemas import JointActionCandidate, Observation


class _Environment:
    def __init__(self) -> None:
        self.state = 0
        self.restore_calls = 0

    def snapshot(self):
        return self.state

    def restore(self, snapshot):
        self.state = snapshot
        self.restore_calls += 1

    def step(self, action):
        self.state += 1
        return Observation("episode", self.state, "task", tuple(action))

    def get_success(self):
        return self.state >= 2

    def get_task_progress(self):
        return self.state / 2

    def get_object_states(self):
        return {"object": {"position": (self.state, 0, 0)}}

    def get_contacts(self):
        return ({"body_a": "left", "body_b": "object"},)


def test_oracle_predictor_branches_and_restores_environment() -> None:
    environment = _Environment()
    predictor = OraclePredictor(environment)
    observation = Observation("episode", 0, "task", (0.0,) * 14)
    candidate = JointActionCandidate.from_sequence("candidate", [[0.0] * 14] * 4)

    future = predictor.predict(observation, candidate)

    assert len(future.frames) == 2
    assert future.metadata["task_success"]
    assert future.metadata["executed_horizon"] == 2
    assert future.frames[-1].progress == 1.0
    assert environment.state == 0
    assert environment.restore_calls == 1


def test_resilient_batch_keeps_candidate_local_execution_failure() -> None:
    class _FailingEnvironment(_Environment):
        def step(self, action):
            if action[0] == 1.0:
                raise RuntimeError("path parameterization failed")
            return super().step(action)

    environment = _FailingEnvironment()
    predictor = OraclePredictor(environment)
    observation = Observation("episode", 0, "task", (0.0,) * 14)
    candidates = (
        JointActionCandidate.from_sequence("valid", [[0.0] * 14]),
        JointActionCandidate.from_sequence("invalid", [[1.0] * 14]),
    )

    futures = predictor.predict_batch_resilient(observation, candidates)

    assert len(futures[0].frames) == 1
    assert len(futures[1].frames) == 1
    assert futures[1].frames[0].state == observation.state
    assert futures[1].metadata["executed_horizon"] == 0
    assert futures[1].metadata["failure_frame_role"] == "pre_execution_state_sentinel"
    assert futures[1].metadata["execution_failed"] is True
    assert futures[1].metadata["execution_error"]["type"] == "RuntimeError"
    assert environment.state == 0
    assert environment.restore_calls == 2
