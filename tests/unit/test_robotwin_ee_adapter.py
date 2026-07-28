import numpy as np
import pytest

from cowam.environments.robotwin import RoboTwinEEAdapter


class _Task:
    take_action_cnt = 0

    def __init__(self) -> None:
        self.calls = []

    def take_action(self, action, *, action_type):
        self.calls.append((np.asarray(action), action_type))
        self.take_action_cnt += 1

    def get_obs(self):
        return {
            "joint_action": {"vector": np.zeros(14)},
            "observation": {},
        }

    def get_instruction(self):
        return "test"

    def check_success(self):
        return False


def test_ee_adapter_executes_native_absolute_ee_action() -> None:
    task = _Task()
    adapter = RoboTwinEEAdapter(task)
    action = np.arange(16, dtype=np.float32)
    observation = adapter.step(action)
    assert observation.step == 1
    assert task.calls[0][1] == "ee"
    np.testing.assert_array_equal(task.calls[0][0], action)


def test_ee_adapter_rejects_qpos_dimension() -> None:
    adapter = RoboTwinEEAdapter(_Task())
    with pytest.raises(ValueError, match="16-D EE"):
        adapter.step(np.zeros(14))
