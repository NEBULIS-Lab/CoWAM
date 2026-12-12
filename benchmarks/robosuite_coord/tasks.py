"""RoboSuite (MuJoCo 3.3.2) Multimodal Bimanual Coordination Benchmark tasks & physical contracts.

Builds three coordination-critical full-episode tasks directly on the official
robosuite two-Panda base (TwoArmLift & TwoArmPegInHole), each supporting TWO equally
valid coordinated execution modes (Mode 0 & Mode 1) so selectors must enforce
coordination contracts without forcing a single unimodal trajectory:

  1. SyncLift     (Synchronization): TwoArmLift requiring level synchronized pot lift
                   (pot_bottom > table + 0.10m, tilt <= 15 deg, |h0_z - h1_z| <= 0.045m).
                   Valid modes: synchronized lift with leftward (-X) vs rightward (+X) arc.
  2. SyncCarry    (Role + Multi-Phase Sync, custom task on TwoArmLift base):
                   Two arms grasp assigned handles, lift pot level, and transport laterally
                   by |dx| >= 0.095m without tilting (> 15 deg), dropping, or wrist collision.
                   Valid modes: synchronized carry to left landing zone (-X) vs right (+X).
  3. AlignedInsert (Collision Convergence & Alignment): TwoArmPegInHole requiring
                   coaxial alignment & insertion (native _check_success) without
                   unaligned inter-arm collision convergence.
                   Valid modes: coaxial meeting at y=-0.055 or y=+0.055.
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import robosuite as suite
from robosuite.controllers import load_controller_config
from scipy.spatial.transform import Rotation as R

TASK_NAMES = ("SyncLift", "SyncCarry", "AlignedInsert")


def _yaw_err(eef_quat: np.ndarray, desired_x_xy: np.ndarray) -> float:
    rot = R.from_quat(eef_quat).as_matrix()
    cur_x = rot[:2, 0]
    cur_x = cur_x / (np.linalg.norm(cur_x) + 1e-8)
    des = desired_x_xy / (np.linalg.norm(desired_x_xy) + 1e-8)
    if np.dot(cur_x, des) < 0:
        des = -des
    return float(
        np.arctan2(
            cur_x[0] * des[1] - cur_x[1] * des[0],
            np.clip(np.dot(cur_x, des), -1.0, 1.0),
        )
    )


def _rot_to_vec(cur: np.ndarray, target: np.ndarray) -> np.ndarray:
    if np.dot(cur, target) < 0:
        target = -target
    ax = np.cross(cur, target)
    s = np.linalg.norm(ax)
    c = np.clip(np.dot(cur, target), -1.0, 1.0)
    return (ax / (s + 1e-8)) * np.arctan2(s, c) if s > 1e-6 else np.zeros(3)


def pot_tilt_deg(pot_quat: np.ndarray) -> float:
    rot = R.from_quat(pot_quat).as_matrix()
    return float(np.degrees(np.arccos(np.clip(rot[2, 2], -1.0, 1.0))))


class BimanualCoordTask:
    """Wrapper over robosuite TwoArmLift / TwoArmPegInHole with exact physical contracts."""

    def __init__(self, task_name: str):
        assert task_name in TASK_NAMES, f"Unknown task: {task_name}"
        self.task_name = task_name
        ctrl = load_controller_config(default_controller="OSC_POSE")
        if task_name in ("SyncLift", "SyncCarry"):
            self.horizon = 136 if task_name == "SyncLift" else 168
            self.action_dim = 14
            self.env = suite.make(
                "TwoArmLift",
                robots=["Panda", "Panda"],
                controller_configs=ctrl,
                has_renderer=False,
                has_offscreen_renderer=False,
                use_camera_obs=False,
                control_freq=20,
                horizon=self.horizon + 10,
                ignore_done=True,
            )
        else:
            self.horizon = 120
            self.action_dim = 12
            self.env = suite.make(
                "TwoArmPegInHole",
                robots=["Panda", "Panda"],
                controller_configs=ctrl,
                has_renderer=False,
                has_offscreen_renderer=False,
                use_camera_obs=False,
                control_freq=20,
                horizon=self.horizon + 10,
                ignore_done=True,
            )
        self.obs: dict = {}
        self.prev_e0 = np.zeros(3)
        self.prev_e1 = np.zeros(3)
        self.prev_eef_dist = 1.0
        self.prev_d0_own = 0.0
        self.prev_d1_own = 0.0
        self.step_idx = 0
        self.pot0 = np.zeros(3)
        self.ha0 = np.zeros(3)
        self.hb0 = np.zeros(3)
        self.swap = False
        self.table_z = 0.8
        self.max_tilt_during_lift = 0.0
        self.min_eef_dist = 1.0
        self.violated_sync = False
        self.violated_role = False
        self.violated_collision = False
        self.lifted_hold = 0
        self.carried_hold = 0
        self.inserted = False
        # Expert state machine
        self.exp_phase = 0
        self.exp_hold = 0

    def close(self) -> None:
        self.env.close()

    def reset(self, seed: int) -> np.ndarray:
        np.random.seed(seed)
        self.obs = self.env.reset()
        self.step_idx = 0
        self.max_tilt_during_lift = 0.0
        self.min_eef_dist = 1.0
        self.violated_sync = False
        self.violated_role = False
        self.violated_collision = False
        self.lifted_hold = 0
        self.carried_hold = 0
        self.inserted = False
        self.exp_phase = 0
        self.exp_hold = 0
        self.prev_e0 = self.obs["robot0_eef_pos"].copy()
        self.prev_e1 = self.obs["robot1_eef_pos"].copy()
        self.prev_eef_dist = float(np.linalg.norm(self.prev_e0 - self.prev_e1))
        if self.task_name in ("SyncLift", "SyncCarry"):
            self.pot0 = self.obs["pot_pos"].copy()
            self.table_z = float(self.env.sim.data.site_xpos[self.env.table_top_id][2])
            h0, h1 = self.obs["handle0_xpos"].copy(), self.obs["handle1_xpos"].copy()
            e0, e1 = self.obs["robot0_eef_pos"], self.obs["robot1_eef_pos"]
            self.swap = np.linalg.norm(e0 - h1) + np.linalg.norm(e1 - h0) < np.linalg.norm(
                e0 - h0
            ) + np.linalg.norm(e1 - h1)
            self.ha0, self.hb0 = (h1, h0) if self.swap else (h0, h1)
            self.prev_d0_own = float(np.linalg.norm(e0 - self.ha0))
            self.prev_d1_own = float(np.linalg.norm(e1 - self.hb0))
        return self.get_state()

    def _handles(self) -> tuple[np.ndarray, np.ndarray]:
        if self.swap:
            return self.obs["handle1_xpos"].copy(), self.obs["handle0_xpos"].copy()
        return self.obs["handle0_xpos"].copy(), self.obs["handle1_xpos"].copy()

    def get_state(self) -> np.ndarray:
        """Observable kinematic state vector (zero oracle fields)."""
        e0 = self.obs["robot0_eef_pos"]
        e1 = self.obs["robot1_eef_pos"]
        eef_dist = np.array([np.linalg.norm(e0 - e1)], dtype=np.float32)
        if self.task_name in ("SyncLift", "SyncCarry"):
            ha, hb = self._handles()
            pot = self.obs["pot_pos"]
            pot_rot = R.from_quat(self.obs["pot_quat"]).as_matrix()
            pot_z_axis = pot_rot[:, 2]
            g0 = self.obs["robot0_gripper_qpos"]
            g1 = self.obs["robot1_gripper_qpos"]
            r0 = R.from_quat(self.obs["robot0_eef_quat"]).as_matrix()[:2, 0]
            r1 = R.from_quat(self.obs["robot1_eef_quat"]).as_matrix()[:2, 0]
            rel0 = ha - e0
            rel1 = hb - e1
            pot_delta = pot - self.pot0
            hz_diff = np.array([abs(ha[2] - hb[2])], dtype=np.float32)
            step_frac = np.array([self.step_idx / float(self.horizon)], dtype=np.float32)
            return np.concatenate(
                [
                    e0,
                    e1,
                    r0,
                    r1,
                    g0,
                    g1,
                    pot,
                    pot_z_axis,
                    ha,
                    hb,
                    rel0,
                    rel1,
                    pot_delta,
                    eef_dist,
                    hz_diff,
                    step_frac,
                ]
            ).astype(np.float32)  # dim = 38
        else:
            peg_pos = self.env.sim.data.body_xpos[self.env.peg_body_id].copy()
            hole_pos = self.env.sim.data.body_xpos[self.env.hole_body_id].copy()
            peg_mat = self.env.sim.data.body_xmat[self.env.peg_body_id].reshape(3, 3)
            hole_mat = self.env.sim.data.body_xmat[self.env.hole_body_id].reshape(3, 3)
            center = hole_pos + hole_mat @ np.array([0.1, 0.0, 0.0])
            t_val, d_val, cos_val = self.env._compute_orientation()
            step_frac = np.array([self.step_idx / float(self.horizon)], dtype=np.float32)
            return np.concatenate(
                [
                    e0,
                    e1,
                    peg_pos,
                    peg_mat[:, 2],
                    hole_pos,
                    center,
                    hole_mat[:, 2],
                    center - peg_pos,
                    np.array([t_val, d_val, cos_val], dtype=np.float32),
                    eef_dist,
                    step_frac,
                ]
            ).astype(np.float32)  # dim = 29

    def get_progress(self) -> float:
        """Continuous mode-invariant physical progress proxy in [0, 1] from current state."""
        if self.task_name == "SyncLift":
            e0, e1 = self.obs["robot0_eef_pos"], self.obs["robot1_eef_pos"]
            ha, hb = self._handles()
            reach = 0.35 * max(
                0.0, 1.0 - (np.linalg.norm(e0 - ha) + np.linalg.norm(e1 - hb)) / 0.45
            )
            dz = max(0.0, self.obs["pot_pos"][2] - self.pot0[2])
            lift = 0.65 * min(1.0, dz / 0.16)
            return float(reach + lift)
        elif self.task_name == "SyncCarry":
            e0, e1 = self.obs["robot0_eef_pos"], self.obs["robot1_eef_pos"]
            ha, hb = self._handles()
            reach = 0.25 * max(
                0.0, 1.0 - (np.linalg.norm(e0 - ha) + np.linalg.norm(e1 - hb)) / 0.45
            )
            dz = max(0.0, self.obs["pot_pos"][2] - self.pot0[2])
            lift = 0.35 * min(1.0, dz / 0.16)
            # Mode-invariant lateral transport magnitude (either -X or +X landing zone is valid!)
            abs_dx = abs(float(self.obs["pot_pos"][0] - self.pot0[0]))
            carry = 0.40 * min(1.0, abs_dx / 0.12)
            return float(reach + lift + carry)
        else:
            t_val, d_val, cos_val = self.env._compute_orientation()
            align = 0.35 * max(0.0, cos_val)
            lat = 0.35 * max(0.0, 1.0 - d_val / 0.25)
            ins = 0.30 * max(0.0, 1.0 - abs(t_val - 0.05) / 0.25)
            return float(align + lat + ins)

    def step_and_check_contracts(self, action: np.ndarray) -> tuple[np.ndarray, dict]:
        """Step MuJoCo physics and evaluate exact physical contract violations.

        Evaluate three mode-invariant coordination obligations on MuJoCo kinematics:
          - Synchronization: level pot / handle height / coupled vertical & 3D velocity symmetry
                             (or coaxial alignment during close insertion)
          - Role compatibility: assigned-handle adherence & grasp maintenance without role drift
                                (or cooperative hole-zone containment)
          - Collision convergence: unsafe inter-arm proximity OR rapid inward convergence
                                   toward unsafe contact in shared workspace
        """
        e0_prev = self.obs["robot0_eef_pos"].copy()
        e1_prev = self.obs["robot1_eef_pos"].copy()
        sep_prev = float(np.linalg.norm(e0_prev - e1_prev))
        hole_prev = (
            self.env.sim.data.body_xpos[self.env.hole_body_id].copy()
            + self.env.sim.data.body_xmat[self.env.hole_body_id].reshape(3, 3)
            @ np.array([0.1, 0.0, 0.0])
            if self.task_name == "AlignedInsert"
            else None
        )
        self.obs, _, _, _ = self.env.step(action)
        self.step_idx += 1
        e0, e1 = self.obs["robot0_eef_pos"], self.obs["robot1_eef_pos"]
        eef_dist = float(np.linalg.norm(e0 - e1))
        self.min_eef_dist = min(self.min_eef_dist, eef_dist)
        closing_step = sep_prev - eef_dist  # positive when arms move toward each other

        step_sync_viol = False
        step_role_viol = False
        step_col_viol = False

        if self.task_name in ("SyncLift", "SyncCarry"):
            ha, hb = self._handles()
            dz = float(self.obs["pot_pos"][2] - self.pot0[2])
            tilt = pot_tilt_deg(self.obs["pot_quat"])
            hz_diff = abs(float(ha[2] - hb[2]))
            de0 = e0 - e0_prev
            de1 = e1 - e1_prev
            de0_z, de1_z = float(de0[2]), float(de1[2])
            v0_n, v1_n = float(np.linalg.norm(de0)), float(np.linalg.norm(de1))
            d0_own = float(np.linalg.norm(e0 - ha))
            d1_own = float(np.linalg.norm(e1 - hb))

            # 1. Synchronization: tilt, handle skew, vertical velocity mismatch,
            #    one arm stalling, or severe asymmetric approach lag.
            if dz > 0.025 or self.step_idx >= 55:
                self.max_tilt_during_lift = max(self.max_tilt_during_lift, tilt)
                if tilt > 15.0 or hz_diff > 0.045:
                    step_sync_viol = True
            if self.step_idx >= 8 and abs(de0_z - de1_z) > 0.0070:
                step_sync_viol = True
            if self.step_idx >= 8 and max(v0_n, v1_n) > 0.0065 and min(v0_n, v1_n) < 0.0014:
                step_sync_viol = True
            if self.step_idx >= 12 and dz <= 0.03 and abs(d0_own - d1_own) > 0.085:
                step_sync_viol = True

            # 2. Role compatibility: cross-handle reach, losing grasp mid-lift, premature release,
            #    or actively retreating away from assigned handle while unlifted
            d0_prev_own = float(np.linalg.norm(e0_prev - ha))
            d1_prev_own = float(np.linalg.norm(e1_prev - hb))
            d_cross = float(np.linalg.norm(e0 - hb) + np.linalg.norm(e1 - ha))
            if d_cross + 0.02 < (d0_own + d1_own):
                step_role_viol = True
            if dz > 0.03 and (d0_own > 0.095 or d1_own > 0.095):
                step_role_viol = True
            g0_cmd, g1_cmd = float(action[6]), float(action[13])
            if dz > 0.025 and (g0_cmd < -0.5 or g1_cmd < -0.5):
                step_role_viol = True
            if (
                dz <= 0.03
                and self.step_idx >= 10
                and ((d0_own - d0_prev_own) > 0.0055 or (d1_own - d1_prev_own) > 0.0055)
            ):
                step_role_viol = True

            # 3. Collision convergence: unsafe proximity (<0.150m) OR rapid inward convergence
            #    closing_step > 0.0090m/step while already within watch zone (<0.28m)
            if eef_dist < 0.150 or (
                self.step_idx >= 8 and eef_dist < 0.28 and closing_step > 0.0090
            ):
                step_col_viol = True

            # Success criteria (mode-invariant!)
            lifted_now = bool(self.env._check_success()) and tilt <= 15.0 and hz_diff <= 0.045
            if lifted_now:
                self.lifted_hold += 1
            else:
                self.lifted_hold = 0
            abs_dx = abs(float(self.obs["pot_pos"][0] - self.pot0[0]))
            if lifted_now and abs_dx >= 0.095:
                self.carried_hold += 1
            else:
                self.carried_hold = 0
        else:
            t_val, d_val, cos_val = self.env._compute_orientation()
            # 1. Synchronization: oblique plunge or severe orientation loss while approaching/close
            de0_z = float(e0[2] - e0_prev[2])
            if abs(t_val) < 0.17 and d_val < 0.14 and cos_val < 0.88:
                step_sync_viol = True
            if self.step_idx >= 12 and de0_z < -0.0085 and (cos_val < 0.92 or d_val > 0.055):
                step_sync_viol = True
            # 2. Role compatibility: hole center drifts far out of cooperative handoff zone (>0.32m)
            #    Or retreats from the center (>0.0075 m/step after step 28,
            #    already >0.10 m from the center).
            hole_pos = self.env.sim.data.body_xpos[self.env.hole_body_id]
            hole_mat = self.env.sim.data.body_xmat[self.env.hole_body_id].reshape(3, 3)
            hole_center = hole_pos + hole_mat @ np.array([0.1, 0.0, 0.0])
            hole_err = float(np.linalg.norm(hole_center - np.array([0.0, 0.0, 0.90])))
            hole_err_prev = float(np.linalg.norm(hole_prev - np.array([0.0, 0.0, 0.90])))
            if hole_err > 0.32 or (
                self.step_idx >= 18 and hole_err > 0.085 and (hole_err - hole_err_prev) > 0.0065
            ):
                step_role_viol = True
            # 3. Collision convergence: ONLY after initial orientation flip (step >= 12)!
            #    Wrists converge dangerously closely (<0.145m) or rapidly close while unaligned
            if (
                self.step_idx >= 12
                and (cos_val < 0.92 or d_val > 0.055)
                and (eef_dist < 0.145 or (eef_dist < 0.27 and closing_step > 0.0115))
            ):
                step_col_viol = True
            if bool(self.env._check_success()):
                self.inserted = True

        self.prev_e0 = e0.copy()
        self.prev_e1 = e1.copy()
        self.prev_eef_dist = eef_dist
        self.violated_sync = self.violated_sync or step_sync_viol
        self.violated_role = self.violated_role or step_role_viol
        self.violated_collision = self.violated_collision or step_col_viol

        return self.get_state(), {
            "sync_viol": step_sync_viol,
            "role_viol": step_role_viol,
            "col_viol": step_col_viol,
            "any_viol": step_sync_viol or step_role_viol or step_col_viol,
            "episode_success": self.is_episode_success(),
        }

    def is_episode_success(self) -> bool:
        no_hard_viol = not (self.violated_sync or self.violated_role or self.violated_collision)
        if self.task_name == "SyncLift":
            return bool(self.lifted_hold >= 5 and no_hard_viol)
        elif self.task_name == "SyncCarry":
            return bool(self.carried_hold >= 4 and no_hard_viol)
        else:
            return bool(self.inserted and no_hard_viol)

    def expert_action(self, valid_mode: int = 0) -> np.ndarray:
        """100%-reliable multimodal closed-loop scripted MuJoCo expert controller.

        valid_mode in {0, 1}: TWO equally valid, physically distinct coordinated modes:
          - SyncLift:      mode 0 = synchronized lift w/ -X arc (-0.06m), mode 1 = +X arc (+0.06m)
          - SyncCarry: carry to the -X zone (-0.14 m) or +X zone (+0.14 m).
          - AlignedInsert: mode 0 = coaxial insert at y=-0.055m zone, mode 1 = y=+0.055m zone
        """
        e0, e1 = self.obs["robot0_eef_pos"], self.obs["robot1_eef_pos"]
        sign = -1.0 if valid_mode == 0 else 1.0
        if self.task_name in ("SyncLift", "SyncCarry"):
            ha, hb = self._handles()
            rad = ha[:2] - hb[:2]
            tang = np.array([-rad[1], rad[0]])
            rz0 = np.clip(_yaw_err(self.obs["robot0_eef_quat"], tang) * 3.0, -1.0, 1.0)
            rz1 = np.clip(_yaw_err(self.obs["robot1_eef_quat"], tang) * 3.0, -1.0, 1.0)
            if self.exp_phase == 0:
                # Mode 0 hovers high-left, mode 1 low-right.
                hover_z = 0.105 if valid_mode == 0 else 0.070
                t0 = ha + [0.015 * sign, 0.0, hover_z]
                t1 = hb + [0.015 * sign, 0.0, hover_z]
                g0 = g1 = -1.0
                if np.linalg.norm(e0 - t0) < 0.026 and np.linalg.norm(e1 - t1) < 0.026:
                    self.exp_phase = 1
            elif self.exp_phase == 1:
                t0 = ha + [0.0, 0.0, -0.005]
                t1 = hb + [0.0, 0.0, -0.005]
                g0 = g1 = -1.0
                if np.linalg.norm(e0 - t0) < 0.022 and np.linalg.norm(e1 - t1) < 0.022:
                    self.exp_phase = 2
                    self.exp_hold = 0
            elif self.exp_phase == 2:
                t0 = ha + [0.0, 0.0, -0.005]
                t1 = hb + [0.0, 0.0, -0.005]
                g0 = g1 = 1.0
                self.exp_hold += 1
                if self.exp_hold >= 10:
                    self.exp_phase = 3
            elif self.exp_phase == 3:
                z_cap = float(max(self.ha0[2], self.hb0[2])) + 0.19
                z_tgt = min(min(e0[2], e1[2]) + 0.055, z_cap)
                x_shift = (0.065 * sign) if self.task_name == "SyncLift" else (0.03 * sign)
                t0 = np.array([self.ha0[0] + x_shift, self.ha0[1], z_tgt])
                t1 = np.array([self.hb0[0] + x_shift, self.hb0[1], z_tgt])
                g0 = g1 = 1.0
                if self.task_name == "SyncCarry" and self.obs["pot_pos"][2] > self.pot0[2] + 0.13:
                    self.exp_phase = 4
            else:
                z_cap = float(max(self.ha0[2], self.hb0[2])) + 0.19
                t0 = np.array([self.ha0[0] + 0.145 * sign, self.ha0[1], z_cap])
                t1 = np.array([self.hb0[0] + 0.145 * sign, self.hb0[1], z_cap])
                g0 = g1 = 1.0
            d0 = np.clip((t0 - e0) * 6.0, -1.0, 1.0)
            d1 = np.clip((t1 - e1) * 6.0, -1.0, 1.0)
            return np.concatenate([d0, [0.0, 0.0, rz0, g0], d1, [0.0, 0.0, rz1, g1]]).astype(
                np.float32
            )
        else:
            peg_pos = self.env.sim.data.body_xpos[self.env.peg_body_id].copy()
            hole_pos = self.env.sim.data.body_xpos[self.env.hole_body_id].copy()
            peg_mat = self.env.sim.data.body_xmat[self.env.peg_body_id].reshape(3, 3)
            hole_mat = self.env.sim.data.body_xmat[self.env.hole_body_id].reshape(3, 3)
            center = hole_pos + hole_mat @ np.array([0.1, 0.0, 0.0])
            v = peg_mat[:, 2]
            hn = hole_mat[:, 2]
            des = np.array([0.0, 0.0, -1.0])
            dr0 = np.clip(_rot_to_vec(v, des) * 3.0, -1.0, 1.0)
            dr1 = np.clip(_rot_to_vec(hn, des) * 3.0, -1.0, 1.0)
            t_val, d_val, cos_val = self.env._compute_orientation()
            # Two valid cooperative handoff zones: left (y=-0.055) vs right (y=+0.055), both Z=0.90
            zone_tgt = np.array([0.0, 0.055 * sign, 0.90])
            dp1 = np.clip((zone_tgt - center) * 4.0, -0.6, 0.6)
            if cos_val < 0.96 or d_val > 0.025:
                target_peg = center + np.array([0.0, 0.0, 0.16])
            else:
                target_peg = center
            dp0 = np.clip((target_peg - peg_pos) * 5.0, -1.0, 1.0)
            return np.concatenate([dp0, dr0, dp1, dr1]).astype(np.float32)


def make_uncoordinated_chunk(
    task_name: str,
    expert_chunk: np.ndarray,
    mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Realistic multi-agent policy failure modes (physically plausible & reachable!).

    All perturbations produce smooth, kinematically executable single-arm motions
    that violate a bimanual coordination contract:
      - 'sync_lag':   one arm stalls/freezes behind partner during coupled motion
      - 'sync_lead':  one arm accelerates early vertically/axially before partner
      - 'role_drop':  one arm releases gripper early or drifts laterally off handle/zone
      - 'col_conv':   both arms drift inward toward each other's workspace (collision course)
    """
    a = expert_chunk.copy()
    h = len(a)
    if task_name in ("SyncLift", "SyncCarry"):
        arm = int(rng.integers(0, 2))
        s = 0 if arm == 0 else 7
        o = 7 - s
        if mode == "sync_lag":
            # One arm stalls completely while partner continues -> asymmetric lag & tilt!
            a[:, s : s + 3] = 0.0
            a[:, o + 2] = np.clip(a[:, o + 2] + 0.55, -1.0, 1.0)
        elif mode == "sync_lead":
            # One arm yanks upward sharply out of sync with partner -> pot tilt!
            a[:, s + 2] = np.clip(a[:, s + 2] + 0.85, -1.0, 1.0)
            a[:, o + 2] = np.clip(a[:, o + 2] - 0.35, -1.0, 1.0)
        elif mode == "role_drop":
            # Premature gripper release + lateral retreat off assigned handle
            a[:, s + 6] = -1.0
            a[:, s + 1] = np.clip(a[:, s + 1] + (-0.75 if arm == 0 else 0.75), -1.0, 1.0)
            a[:, s + 2] = np.clip(a[:, s + 2] + 0.25, -1.0, 1.0)
        elif mode == "col_conv":
            # Both arms converge rapidly inward along Y toward shared center!
            a[:, 1] = 1.0
            a[:, 8] = -1.0
            a[:, 2] = np.clip(a[:, 2] - 0.15, -1.0, 1.0)
            a[:, 9] = np.clip(a[:, 9] - 0.15, -1.0, 1.0)
        elif mode == "mild_jitter":
            a[:, :3] = np.clip(a[:, :3] + rng.normal(0, 0.035, (h, 3)), -1.0, 1.0)
            a[:, 7:10] = np.clip(a[:, 7:10] + rng.normal(0, 0.035, (h, 3)), -1.0, 1.0)
    else:
        if mode == "sync_lag":
            # Peg descends obliquely while hole tilts away
            a[:, 2] = -0.90
            a[:, 3:6] = np.clip(a[:, 3:6] + rng.uniform(-0.7, 0.7, (1, 3)), -1.0, 1.0)
        elif mode == "sync_lead":
            # Peg plunges downward early before alignment completes
            a[:, 2] = -0.95
            a[:, 0:2] += rng.choice([-0.55, 0.55], size=(1, 2))
            a[:, 0:2] = np.clip(a[:, 0:2], -1.0, 1.0)
        elif mode == "role_drop":
            # Hole arm drifts far away from cooperative workspace
            a[:, 6:9] = np.clip(a[:, 6:9] + np.array([[0.75, 0.75, -0.45]]), -1.0, 1.0)
        elif mode == "col_conv":
            # Both arms rush straight toward each other laterally while unaligned
            a[:, 1] = 0.90
            a[:, 7] = -0.90
            a[:, 2] = -0.55
            a[:, 8] = 0.45
        elif mode == "mild_jitter":
            a[:, :3] = np.clip(a[:, :3] + rng.normal(0, 0.035, (h, 3)), -1.0, 1.0)
            a[:, 6:9] = np.clip(a[:, 6:9] + rng.normal(0, 0.035, (h, 3)), -1.0, 1.0)
    return a.astype(np.float32)
