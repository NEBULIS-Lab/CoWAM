from __future__ import annotations

from dataclasses import dataclass

import pytest

from cowam.coordination import PilotProgressEvaluator


@dataclass
class _Pose:
    p: tuple[float, float, float]


class _Object:
    def __init__(self, position: tuple[float, float, float]) -> None:
        self.position = position

    def get_pose(self) -> _Pose:
        return _Pose(self.position)

    def get_functional_point(self, _index: int, _return_type: str = "list"):
        return self.position


class _Task:
    def __init__(self) -> None:
        self.success = False

    def check_success(self) -> bool:
        return self.success


def test_lift_pot_progress_tracks_height_and_success() -> None:
    task = _Task()
    task.pot = _Object((0.0, 0.0, 0.78))
    evaluator = PilotProgressEvaluator.from_task("lift_pot", task)

    assert evaluator(task) == pytest.approx(0.0)
    task.pot.position = (0.0, 0.0, 0.80)
    assert evaluator(task) == pytest.approx(0.5)
    task.success = True
    assert evaluator(task) == 1.0


def test_handover_progress_tracks_distance_to_target() -> None:
    task = _Task()
    task.box = _Object((0.0, 0.0, 0.9))
    task.target_box = _Object((1.0, 0.0, 0.9))
    evaluator = PilotProgressEvaluator.from_task("handover_block", task)

    task.box.position = (0.75, 0.0, 0.9)

    assert evaluator(task) == pytest.approx(0.75)


def test_dual_bottle_progress_averages_both_targets() -> None:
    task = _Task()
    task.bottle1 = _Object((-1.0, 0.0, 1.0))
    task.bottle2 = _Object((1.0, 0.0, 1.0))
    task.left_target_pose = (0.0, 0.0, 1.0)
    task.right_target_pose = (0.0, 0.0, 1.0)
    evaluator = PilotProgressEvaluator.from_task("pick_dual_bottles", task)

    task.bottle1.position = (-0.5, 0.0, 1.0)
    task.bottle2.position = (0.5, 0.0, 1.0)

    assert evaluator(task) == pytest.approx(0.5)
