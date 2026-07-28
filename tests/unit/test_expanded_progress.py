from dataclasses import dataclass

import pytest

from cowam.coordination.expanded import ExpandedProgressEvaluator


@dataclass
class _Pose:
    p: tuple[float, float, float]


class _Object:
    def __init__(self, position: tuple[float, float, float]) -> None:
        self.position = position

    def get_pose(self) -> _Pose:
        return _Pose(self.position)

    def get_functional_point(self, index: int):
        offset = -0.04 if index == 0 else 0.04
        return (self.position[0], self.position[1] + offset, self.position[2])


class _Task:
    success = False

    def check_success(self) -> bool:
        return self.success


def test_dual_shoe_progress_tracks_both_targets() -> None:
    task = _Task()
    task.shoe_box = _Object((0.0, 0.0, 0.75))
    task.left_shoe = _Object((-0.2, -0.04, 0.75))
    task.right_shoe = _Object((0.2, 0.04, 0.75))
    evaluator = ExpandedProgressEvaluator.from_task("place_dual_shoes", task)
    task.left_shoe.position = (-0.1, -0.04, 0.75)
    task.right_shoe.position = (0.1, 0.04, 0.75)
    assert evaluator(task) == pytest.approx(0.5)


def test_stack_progress_tracks_bottom_and_relative_top() -> None:
    task = _Task()
    task.block1_target_pose = (0.0, -0.13, 0.75, 0.0, 1.0, 0.0, 0.0)
    task.block1 = _Object((-0.2, -0.13, 0.75))
    task.block2 = _Object((0.2, -0.13, 0.75))
    evaluator = ExpandedProgressEvaluator.from_task("stack_blocks_two", task)
    initial_cost = evaluator.remaining_cost(task)
    task.block1.position = (-0.1, -0.13, 0.75)
    task.block2.position = (0.05, -0.13, 0.80)
    assert evaluator.remaining_cost(task) < initial_cost
    task.success = True
    assert evaluator(task) == 1.0
