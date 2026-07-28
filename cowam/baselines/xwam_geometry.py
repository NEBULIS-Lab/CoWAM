"""Deterministic X-WAM CLIK proxy for the static geometry baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..proposers.xwam import XWAMSourceCandidate, array_sha256
from ..schemas import JointActionCandidate


@dataclass(frozen=True, slots=True)
class CLIKStepAudit:
    step: int
    side: str
    status: str
    residual: float | None
    joint_limits_ok: bool


@dataclass(frozen=True, slots=True)
class XWAMGeometryConversion:
    candidate_id: str
    source_relative_action_sha256: str
    executed_ee_action_sha256: str
    qpos_proxy_sha256: str | None
    qpos_candidate: JointActionCandidate | None
    steps: tuple[CLIKStepAudit, ...]
    failure_reason: str | None

    @property
    def valid(self) -> bool:
        return self.qpos_candidate is not None and self.failure_reason is None

    @property
    def maximum_residual(self) -> float | None:
        values = [step.residual for step in self.steps if step.residual is not None]
        return max(values) if values else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "source_relative_action_sha256": self.source_relative_action_sha256,
            "executed_ee_action_sha256": self.executed_ee_action_sha256,
            "qpos_proxy_sha256": self.qpos_proxy_sha256,
            "valid": self.valid,
            "maximum_residual": self.maximum_residual,
            "steps": [asdict(step) for step in self.steps],
            "failure_reason": self.failure_reason,
        }


class RoboTwinXWAMGeometryConverter:
    """Use local CLIK once per waypoint without advancing simulator physics."""

    def __init__(
        self,
        task_env: Any,
        *,
        ik_threshold: float = 1e-3,
        joint_limit_tolerance: float = 1e-6,
    ) -> None:
        if ik_threshold <= 0.0 or joint_limit_tolerance < 0.0:
            raise ValueError("IK threshold must be positive and limit tolerance non-negative")
        self.task_env = task_env
        self.robot = task_env.robot
        self.ik_threshold = float(ik_threshold)
        self.joint_limit_tolerance = float(joint_limit_tolerance)
        self.entities = {
            side: getattr(self.robot, f"{side}_entity") for side in ("left", "right")
        }
        self.arm_indices = {}
        self.planners = {}
        for side, entity in self.entities.items():
            active_joints = list(entity.get_active_joints())
            arm_joints = list(getattr(self.robot, f"{side}_arm_joints"))
            indices = tuple(active_joints.index(joint) for joint in arm_joints)
            if len(indices) != 6:
                raise ValueError("X-WAM geometry proxy expects six arm joints per side")
            self.arm_indices[side] = indices
            bridge = getattr(self.robot, f"{side}_mplib_planner", None)
            planner = getattr(bridge, "planner", None)
            if planner is None or not callable(getattr(planner, "IK", None)):
                raise RuntimeError(f"{side} MPLib planner does not expose deterministic IK")
            self.planners[side] = planner

    def _joint_limits_ok(self, planner: Any, solution: np.ndarray) -> bool:
        limits = np.asarray(planner.joint_limits, dtype=np.float64)
        if limits.shape != (solution.size, 2):
            raise ValueError(
                f"Planner joint limits {limits.shape} do not match IK solution {solution.shape}"
            )
        tolerance = self.joint_limit_tolerance
        return bool(
            np.all(solution >= limits[:, 0] - tolerance)
            and np.all(solution <= limits[:, 1] + tolerance)
        )

    @staticmethod
    def _residual(planner: Any, goal_pose: Any, solution: np.ndarray) -> float:
        pinocchio = planner.pinocchio_model
        pinocchio.compute_forward_kinematics(solution)
        link_index = planner.link_name_2_idx[planner.move_group]
        achieved = pinocchio.get_link_pose(link_index)
        return float(goal_pose.distance(achieved))

    def convert(self, source: XWAMSourceCandidate) -> XWAMGeometryConversion:
        candidate_id = source.execution_candidate.candidate_id
        starts = {
            side: np.asarray(entity.get_qpos(), dtype=np.float64).copy()
            for side, entity in self.entities.items()
        }
        current = {side: value.copy() for side, value in starts.items()}
        audits: list[CLIKStepAudit] = []
        qpos_actions: list[np.ndarray] = []
        failure_reason = None
        for step, absolute_action in enumerate(source.absolute_ee_actions):
            solved = {}
            for side, offset in (("left", 0), ("right", 8)):
                target = np.asarray(absolute_action[offset : offset + 7], dtype=np.float64)
                goal_pose = self.robot._trans_from_gripper_to_endlink(
                    target,
                    arm_tag=side,
                )
                planner = self.planners[side]
                transform_goal = getattr(planner, "_transform_goal_to_wrt_base", None)
                solver_goal = (
                    transform_goal(goal_pose) if callable(transform_goal) else goal_pose
                )
                clik = getattr(planner.pinocchio_model, "compute_IK_CLIK", None)
                if callable(clik):
                    link_index = planner.link_name_2_idx[planner.move_group]
                    raw_solution, solved_ok, _ = clik(
                        link_index,
                        solver_goal,
                        current[side],
                        [],
                    )
                    status = "Success" if solved_ok else "CLIK Failed"
                else:
                    status, raw_solution = planner.IK(
                        solver_goal,
                        current[side],
                        n_init_qpos=1,
                        threshold=self.ik_threshold,
                        return_closest=True,
                        verbose=False,
                    )
                if status != "Success" or raw_solution is None:
                    audits.append(CLIKStepAudit(step, side, str(status), None, False))
                    failure_reason = f"{side}_ik_failed_at_step_{step}:{status}"
                    break
                solution = np.asarray(raw_solution, dtype=np.float64)
                limits_ok = self._joint_limits_ok(planner, solution)
                residual = self._residual(planner, solver_goal, solution)
                audits.append(CLIKStepAudit(step, side, str(status), residual, limits_ok))
                if not limits_ok or residual > self.ik_threshold:
                    cause = "joint_limits" if not limits_ok else "residual"
                    failure_reason = f"{side}_{cause}_failed_at_step_{step}"
                    break
                solved[side] = solution
            if failure_reason is not None:
                break
            current.update(solved)
            qpos_actions.append(
                np.concatenate(
                    (
                        current["left"][np.asarray(self.arm_indices["left"])],
                        [float(np.clip(absolute_action[7], 0.0, 1.0))],
                        current["right"][np.asarray(self.arm_indices["right"])],
                        [float(np.clip(absolute_action[15], 0.0, 1.0))],
                    )
                )
            )

        if failure_reason is not None:
            return XWAMGeometryConversion(
                candidate_id,
                source.relative_action_sha256,
                source.absolute_ee_sha256,
                None,
                None,
                tuple(audits),
                failure_reason,
            )
        qpos_array = np.ascontiguousarray(qpos_actions, dtype=np.float32)
        qpos_digest = array_sha256(qpos_array)
        qpos_candidate = JointActionCandidate.from_sequence(
            candidate_id=candidate_id,
            actions=qpos_array,
            generation_seed=source.execution_candidate.generation_seed,
            metadata={
                "proposer": "xwam",
                "representation_role": "static_geometry_proxy_only",
                "source_relative_action_sha256": source.relative_action_sha256,
                "executed_ee_action_sha256": source.absolute_ee_sha256,
                "qpos_proxy_sha256": qpos_digest,
            },
        )
        return XWAMGeometryConversion(
            candidate_id,
            source.relative_action_sha256,
            source.absolute_ee_sha256,
            qpos_digest,
            qpos_candidate,
            tuple(audits),
            None,
        )
