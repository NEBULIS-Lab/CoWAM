import numpy as np

from cowam.environments import RoboTwinAdapter, SapienStateCodec


class _Physics:
    def __init__(self) -> None:
        self.state = b"physics-before"

    def pack(self) -> bytes:
        return self.state

    def unpack(self, state: bytes) -> None:
        self.state = state


class _Scene:
    def __init__(self) -> None:
        self.physics = _Physics()
        self.poses = b"poses-before"
        self.render_updates = 0

    def get_physx_system(self) -> _Physics:
        return self.physics

    def pack_poses(self) -> bytes:
        return self.poses

    def unpack_poses(self, poses: bytes) -> None:
        self.poses = poses

    def update_render(self) -> None:
        self.render_updates += 1


def test_sapien_state_codec_restores_physics_and_poses() -> None:
    scene = _Scene()
    codec = SapienStateCodec()
    physics, poses = codec.pack(scene)
    scene.physics.state = b"physics-after"
    scene.poses = b"poses-after"

    codec.unpack(scene, physics, poses)

    assert scene.physics.state == b"physics-before"
    assert scene.poses == b"poses-before"
    assert scene.render_updates == 1


class _Joint:
    def __init__(self, name: str, target: float, velocity_target: float) -> None:
        self.name = name
        self.target = target
        self.velocity_target = velocity_target

    def get_name(self) -> str:
        return self.name

    def get_drive_target(self) -> np.ndarray:
        return np.asarray([self.target], dtype=np.float32)

    def get_drive_velocity_target(self) -> np.ndarray:
        return np.asarray([self.velocity_target], dtype=np.float32)

    def set_drive_target(self, value: float) -> None:
        self.target = float(value)

    def set_drive_velocity_target(self, value: float) -> None:
        self.velocity_target = float(value)


class _Robot:
    def __init__(self) -> None:
        self.left_active_joints = [_Joint("left-0", 0.1, 0.01)]
        self.right_active_joints = [_Joint("right-0", -0.2, -0.02)]
        self.left_gripper_val = 0.25
        self.right_gripper_val = 0.75


class _Task:
    def __init__(self) -> None:
        self.scene = _Scene()
        self.robot = _Robot()


def test_robotwin_snapshot_restores_joint_drives_and_gripper_cache() -> None:
    task = _Task()
    adapter = RoboTwinAdapter(task)
    snapshot = adapter.snapshot()

    task.robot.left_active_joints[0].set_drive_target(1.0)
    task.robot.left_active_joints[0].set_drive_velocity_target(2.0)
    task.robot.right_active_joints[0].set_drive_target(3.0)
    task.robot.right_active_joints[0].set_drive_velocity_target(4.0)
    task.robot.left_gripper_val = 0.0
    task.robot.right_gripper_val = 0.0

    adapter.restore(snapshot)

    assert task.robot.left_active_joints[0].target == np.float32(0.1)
    assert task.robot.left_active_joints[0].velocity_target == np.float32(0.01)
    assert task.robot.right_active_joints[0].target == np.float32(-0.2)
    assert task.robot.right_active_joints[0].velocity_target == np.float32(-0.02)
    assert task.robot.left_gripper_val == 0.25
    assert task.robot.right_gripper_val == 0.75
