from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from franka_env.config import ControlConfig, StabilizationConfig
from franka_env.control.joint_pd import JointPDController
from franka_env.env.franka_scene import FrankaScene
from franka_env.env.mujoco_viewer import ViewerOverlay
from franka_env.env.robot_state import RobotState


@dataclass
class DSTrackingResult:
    start_pos: np.ndarray
    goal_pos: np.ndarray
    ds_path: np.ndarray
    ee_trace: np.ndarray
    final_state: RobotState
    converged: bool
    q_path: np.ndarray | None = None
    q_trace: np.ndarray | None = None
    target_q: np.ndarray | None = None


class PinocchioStabilizer:
    """Pure robot-side tracker utilities.

    Algorithm construction lives outside ``franka_env``. Callers may pass a
    velocity callback to this helper, or use ``FrankaEnvironment.step`` directly.
    """

    def __init__(
        self,
        scene: FrankaScene,
        controller: JointPDController,
        control_config: ControlConfig,
        stabilization_config: StabilizationConfig,
        ds_config=None,
        overlay: ViewerOverlay | None = None,
    ):
        self.scene = scene
        self.controller = controller
        self.control_config = control_config
        self.config = stabilization_config
        self.overlay = overlay
        self.pin = None
        self.pin_model = None
        self.pin_data = None
        self.ee_frame_id = None
        self.ee_nominal_rotation = None

    def stabilize_to_target(self, *args, **kwargs) -> DSTrackingResult:
        raise RuntimeError(
            "PinocchioStabilizer no longer constructs DS policies. Build the policy in main.py "
            "or dt.pipeline, then track it via FrankaEnvironment.step or track_velocity_policy()."
        )

    def track_velocity_policy(
        self,
        initial_q_ref: np.ndarray,
        velocity_policy: Callable[[np.ndarray], np.ndarray],
        target_q: np.ndarray,
        viewer=None,
        tolerance: float = 0.01,
        max_duration: float | None = None,
    ) -> DSTrackingResult:
        """Track an externally supplied joint-space velocity policy."""

        arm_idx = self.scene.ids.arm_qpos_idx
        q_min = self.scene.model.jnt_range[: self.scene.model.njnt, 0][: len(arm_idx)]
        q_max = self.scene.model.jnt_range[: self.scene.model.njnt, 1][: len(arm_idx)]
        dt = 1.0 / self.config.control_rate
        sim_dt = self.scene.model.opt.timestep
        sim_substeps = max(1, int(round(dt / sim_dt)))
        duration = self.config.max_duration if max_duration is None else float(max_duration)
        max_steps = max(1, int(duration * self.config.control_rate))

        q_ref = np.asarray(initial_q_ref, dtype=np.float64).copy()
        target_q = np.asarray(target_q, dtype=np.float64)
        start_pos = self.scene.ee_position()
        ee_path = [start_pos.copy()]
        q_path = [q_ref.copy()]
        ee_trace = [start_pos.copy()]
        q_trace = [self.scene.data.qpos[arm_idx].copy()]
        converged = False
        if self.overlay is not None:
            self.overlay.prepare_pose_ghosts(q_ref, target_q)

        for _ in range(max_steps):
            if viewer is not None and not viewer.is_running():
                break
            q_dot = np.asarray(velocity_policy(q_ref), dtype=np.float64)
            q_ref = np.clip(q_ref + dt * q_dot, q_min, q_max)
            q_path.append(q_ref.copy())
            ee_path.append(self.scene.ee_position().copy())

            for _ in range(sim_substeps):
                if viewer is not None and not viewer.is_running():
                    break
                step_t0 = time.time()
                self.controller.apply(q_ref)
                self.scene.step()
                ee_trace.append(self.scene.ee_position())
                q_trace.append(self.scene.data.qpos[arm_idx].copy())
                if viewer is not None and self.overlay is not None:
                    self.overlay.draw_pose_ghosts(viewer)
                    viewer.sync()
                    remain = sim_dt / self.overlay.config.speed - (time.time() - step_t0)
                    if remain > 0:
                        time.sleep(remain)

            if np.linalg.norm(target_q - self.scene.data.qpos[arm_idx]) <= tolerance:
                converged = True
                break

        q_hold = self.scene.data.qpos[arm_idx].copy()
        ee_trace = self._hold(q_hold, viewer, ee_path, ee_trace)
        return DSTrackingResult(
            start_pos=start_pos,
            goal_pos=self.scene.ee_position(),
            ds_path=np.asarray(ee_path),
            ee_trace=np.asarray(ee_trace),
            final_state=self.scene.get_state(),
            converged=converged,
            q_path=np.asarray(q_path),
            q_trace=np.asarray(q_trace),
            target_q=target_q,
        )

    def reset_to_ee_position(self, ee_position: np.ndarray) -> np.ndarray:
        self._ensure_pinocchio()
        q_seed = self.scene.data.qpos.copy()
        q_seed[self.scene.ids.arm_qpos_idx] = self.scene.config.q_init
        q_goal = self.solve_ik(q_seed, np.asarray(ee_position, dtype=np.float64))
        self.scene.reset(q_goal[self.scene.ids.arm_qpos_idx])
        actual_pos = self.scene.ee_position()
        self.scene.set_target_position(actual_pos)
        return actual_pos

    def solve_ik(self, q_seed: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
        self._ensure_pinocchio()
        pin = self.pin
        q = q_seed.copy()
        if self.pin_model.nq != len(q):
            raise RuntimeError(
                f"Pinocchio model nq={self.pin_model.nq} but MuJoCo qpos size={len(q)}. "
                "MJCF joint order/size mismatch."
            )

        arm_idx = self.scene.ids.arm_qpos_idx
        q_min = self.scene.model.jnt_range[: self.scene.model.njnt, 0]
        q_max = self.scene.model.jnt_range[: self.scene.model.njnt, 1]
        q_arm_min = q_min[: len(arm_idx)]
        q_arm_max = q_max[: len(arm_idx)]

        for _ in range(self.config.ik_max_iters):
            pin.forwardKinematics(self.pin_model, self.pin_data, q)
            pin.updateFramePlacements(self.pin_model, self.pin_data)
            pos = np.asarray(self.pin_data.oMf[self.ee_frame_id].translation)
            pos_err = np.asarray(target_pos) - pos
            rot = np.asarray(self.pin_data.oMf[self.ee_frame_id].rotation)
            ori_err = pin.log3(self.ee_nominal_rotation @ rot.T)
            err = np.concatenate([pos_err, self.config.ik_orientation_weight * ori_err])
            if np.linalg.norm(pos_err) < self.config.ik_tol and np.linalg.norm(ori_err) < self.config.ik_orientation_tol:
                break

            jac_full = pin.computeFrameJacobian(
                self.pin_model,
                self.pin_data,
                q,
                self.ee_frame_id,
                pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
            )
            jac_arm = np.vstack([jac_full[:3, arm_idx], self.config.ik_orientation_weight * jac_full[3:, arm_idx]])
            lhs = jac_arm @ jac_arm.T + self.config.ik_damping * np.eye(6)
            jac_pinv = jac_arm.T @ np.linalg.solve(lhs, np.eye(6))
            dq_task = jac_pinv @ err
            projector = np.eye(len(arm_idx)) - jac_pinv @ jac_arm
            dq_posture = self.config.ik_posture_gain * (self.scene.config.q_init - q[arm_idx])
            dq_arm = dq_task + projector @ dq_posture
            q[arm_idx] += self.config.ik_step * dq_arm
            q[arm_idx] = np.clip(q[arm_idx], q_arm_min, q_arm_max)
        return q

    def differential_ik_step(self, q_seed: np.ndarray, ee_velocity: np.ndarray, dt: float) -> np.ndarray:
        self._ensure_pinocchio()
        pin = self.pin
        q = q_seed.copy()
        arm_idx = self.scene.ids.arm_qpos_idx

        pin.forwardKinematics(self.pin_model, self.pin_data, q)
        pin.updateFramePlacements(self.pin_model, self.pin_data)
        rot = np.asarray(self.pin_data.oMf[self.ee_frame_id].rotation)
        ori_err = pin.log3(self.ee_nominal_rotation @ rot.T)
        task_velocity = np.concatenate([ee_velocity, self.config.ik_orientation_weight * ori_err])

        jac_full = pin.computeFrameJacobian(
            self.pin_model,
            self.pin_data,
            q,
            self.ee_frame_id,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )
        jac_arm = np.vstack([jac_full[:3, arm_idx], self.config.ik_orientation_weight * jac_full[3:, arm_idx]])
        lhs = jac_arm @ jac_arm.T + self.config.ik_damping * np.eye(6)
        jac_pinv = jac_arm.T @ np.linalg.solve(lhs, np.eye(6))
        qdot_task = jac_pinv @ task_velocity
        projector = np.eye(len(arm_idx)) - jac_pinv @ jac_arm
        qdot_posture = self.config.ik_posture_gain * (self.scene.config.q_init - q[arm_idx])
        qdot_arm = qdot_task + projector @ qdot_posture

        q_min = self.scene.model.jnt_range[: self.scene.model.njnt, 0]
        q_max = self.scene.model.jnt_range[: self.scene.model.njnt, 1]
        q_next = q[arm_idx] + dt * qdot_arm
        return np.clip(q_next, q_min[: len(arm_idx)], q_max[: len(arm_idx)])

    def _hold(self, q_hold: np.ndarray, viewer, planned_path, actual_trace) -> list[np.ndarray]:
        trace = [] if actual_trace is None else list(actual_trace)
        sim_dt = self.scene.model.opt.timestep
        hold_steps = max(1, int(round(self.config.hold_seconds / sim_dt)))
        for _ in range(hold_steps):
            if viewer is not None and not viewer.is_running():
                break
            step_t0 = time.time()
            self.controller.apply(q_hold)
            self.scene.step()
            trace.append(self.scene.ee_position())
            if viewer is not None and self.overlay is not None:
                self.overlay.draw_pose_ghosts(viewer)
                viewer.sync()
                remain = sim_dt / self.overlay.config.speed - (time.time() - step_t0)
                if remain > 0:
                    time.sleep(remain)
        return trace

    def _ensure_pinocchio(self) -> None:
        if self.pin_model is not None:
            return
        try:
            pin = self._import_pinocchio()
        except Exception as exc:
            raise ImportError(
                "Pinocchio import failed. ROS Python paths can shadow the conda Pinocchio package; "
                "check PYTHONPATH/sys.path."
            ) from exc

        xml_path = str(self.scene.config.xml_path.with_name("fr3.xml"))
        if hasattr(pin, "buildModelFromMJCF"):
            model = pin.buildModelFromMJCF(xml_path)
        elif hasattr(pin, "buildModelsFromMJCF"):
            model = pin.buildModelsFromMJCF(xml_path)[0]
        else:
            raise RuntimeError("This Pinocchio build does not expose MJCF model builders.")

        frame_id = model.getFrameId(self.scene.config.ee_body_name)
        if frame_id >= model.nframes:
            raise RuntimeError(f"Pinocchio frame not found: {self.scene.config.ee_body_name}")

        self.pin = pin
        self.pin_model = model
        self.pin_data = model.createData()
        self.ee_frame_id = frame_id
        nominal_q = np.zeros(model.nq)
        nominal_q[self.scene.ids.arm_qpos_idx] = self.scene.config.q_init
        pin.forwardKinematics(model, self.pin_data, nominal_q)
        pin.updateFramePlacements(model, self.pin_data)
        self.ee_nominal_rotation = np.asarray(self.pin_data.oMf[frame_id].rotation).copy()

    @staticmethod
    def _import_pinocchio():
        bad_path_tokens = (
            "/opt/ros/",
            "/ros2_ws/",
            "python3.10/site-packages",
            "python3.10/dist-packages",
        )
        sys.path[:] = [
            path for path in sys.path
            if not any(token in path for token in bad_path_tokens)
        ]
        for module_name in list(sys.modules):
            if module_name == "pinocchio" or module_name.startswith("pinocchio."):
                del sys.modules[module_name]
        import pinocchio as pin
        return pin
