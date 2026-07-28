import numpy as np

from cowam.baselines.xwam_geometry import RoboTwinXWAMGeometryConverter
from cowam.proposers.xwam import XWAMSourceCandidate


class _Pose:
    def __init__(self, solution):
        self.solution = np.asarray(solution, dtype=np.float64)

    def distance(self, other):
        return float(np.linalg.norm(self.solution - other.solution))


class _Pinocchio:
    def __init__(self):
        self.solution = None

    def compute_forward_kinematics(self, solution):
        self.solution = np.asarray(solution, dtype=np.float64)

    def get_link_pose(self, _index):
        return _Pose(self.solution)


class _PlannerRobot:
    def __init__(self):
        self.qpos = np.zeros(6)

    def get_qpos(self):
        return self.qpos.copy()

    def set_qpos(self, qpos, _full):
        self.qpos = np.asarray(qpos).copy()


class _Planner:
    move_group = "ee"
    link_name_2_idx = {"ee": 0}

    def __init__(self, *, fail_at=None):
        self.fail_at = fail_at
        self.calls = 0
        self.pinocchio_model = _Pinocchio()
        self.robot = _PlannerRobot()
        self.joint_limits = np.tile((-10.0, 10.0), (6, 1))

    def IK(self, goal, start, **kwargs):
        assert kwargs["n_init_qpos"] == 1
        if self.calls == self.fail_at:
            self.calls += 1
            return "IK Failed", None
        self.calls += 1
        return "Success", goal.solution.copy()


class _Entity:
    def __init__(self, joints):
        self.joints = joints
        self.qpos = np.zeros(6)

    def get_active_joints(self):
        return self.joints

    def get_qpos(self):
        return self.qpos.copy()


class _Robot:
    def __init__(self, *, right_fail_at=None):
        self.left_arm_joints = [object() for _ in range(6)]
        self.right_arm_joints = [object() for _ in range(6)]
        self.left_entity = _Entity(self.left_arm_joints)
        self.right_entity = _Entity(self.right_arm_joints)
        self.left_mplib_planner = type("Bridge", (), {"planner": _Planner()})()
        self.right_mplib_planner = type(
            "Bridge", (), {"planner": _Planner(fail_at=right_fail_at)}
        )()

    def _trans_from_gripper_to_endlink(self, target, *, arm_tag):
        offset = 0.1 if arm_tag == "right" else 0.0
        return _Pose(np.asarray(target[:6]) + offset)


class _Task:
    def __init__(self, *, right_fail_at=None):
        self.robot = _Robot(right_fail_at=right_fail_at)


def _source():
    initial = np.array(
        [0, 0, 0, 1, 0, 0, 0, 0.5, 0, 0, 0, 1, 0, 0, 0, 0.5],
        dtype=np.float64,
    )
    relative = np.zeros((3, 14), dtype=np.float32)
    relative[:, 0] = 0.01
    relative[:, 7] = -0.01
    return XWAMSourceCandidate.from_output(
        sample_index=0,
        generation_seed=42,
        initial_proprio=initial,
        relative_actions=relative,
    )


def test_clik_proxy_is_complete_deterministic_and_source_linked() -> None:
    source = _source()
    first = RoboTwinXWAMGeometryConverter(_Task()).convert(source)
    second = RoboTwinXWAMGeometryConverter(_Task()).convert(source)
    assert first.valid
    assert first.qpos_candidate is not None
    assert first.qpos_candidate.horizon == 3
    assert len(first.steps) == 6
    assert first.maximum_residual == 0.0
    assert first.qpos_proxy_sha256 == second.qpos_proxy_sha256
    assert first.executed_ee_action_sha256 == source.absolute_ee_sha256
    assert first.qpos_candidate.metadata["representation_role"].endswith("proxy_only")


def test_clik_proxy_retains_explicit_failure_without_replacement() -> None:
    conversion = RoboTwinXWAMGeometryConverter(_Task(right_fail_at=1)).convert(_source())
    assert not conversion.valid
    assert conversion.qpos_candidate is None
    assert conversion.qpos_proxy_sha256 is None
    assert conversion.failure_reason == "right_ik_failed_at_step_1:IK Failed"
    assert conversion.candidate_id.startswith("xwam-sample-00")
