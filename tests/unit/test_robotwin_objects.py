from __future__ import annotations

from dataclasses import dataclass

from cowam.environments import RoboTwinAdapter


@dataclass
class _Pose:
    p: tuple[float, float, float]
    q: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


class _Entity:
    def __init__(self, name: str, position: tuple[float, float, float]) -> None:
        self.name = name
        self.pose = _Pose(position)

    def get_name(self) -> str:
        return self.name

    def get_pose(self) -> _Pose:
        return self.pose


class _ObjectWrapper:
    def __init__(self, actor: _Entity, qpos: tuple[float, ...] = ()) -> None:
        self.actor = actor
        self.qpos = qpos

    def get_pose(self) -> _Pose:
        return self.actor.get_pose()

    def get_qpos(self) -> tuple[float, ...]:
        return self.qpos


class _Scene:
    def __init__(self, actors: list[_Entity]) -> None:
        self.actors = actors

    def get_all_actors(self) -> list[_Entity]:
        return self.actors


class _Task:
    def __init__(self) -> None:
        first = _Entity("001_bottle", (-0.1, 0.0, 0.8))
        second = _Entity("001_bottle", (0.1, 0.0, 0.8))
        self.bottle1 = _ObjectWrapper(first)
        self.bottle2 = _ObjectWrapper(second)
        self.pot = _ObjectWrapper(_Entity("060_kitchenpot", (0.0, 0.0, 0.75)), (0.2,))
        self.ground = _Entity("ground", (0.0, 0.0, 0.0))
        self.scene = _Scene([first, second, self.ground])
        self.progress = 0.4


def test_object_states_preserve_semantic_names_and_articulations() -> None:
    task = _Task()
    adapter = RoboTwinAdapter(
        task,
        tracked_object_fields=("bottle1", "bottle2", "pot"),
    )

    states = adapter.get_object_states()

    assert set(states) == {"bottle1", "bottle2", "pot", "scene/ground[0]"}
    assert states["bottle1"]["position"] == (-0.1, 0.0, 0.8)
    assert states["bottle2"]["position"] == (0.1, 0.0, 0.8)
    assert states["pot"]["qpos"] == (0.2,)
    assert states["pot"]["entity_name"] == "060_kitchenpot"


def test_progress_evaluator_overrides_missing_task_api() -> None:
    task = _Task()
    adapter = RoboTwinAdapter(task, progress_evaluator=lambda current: current.progress)

    assert adapter.get_task_progress() == 0.4
