import time
import sys
from dataclasses import dataclass

import numpy as np

from dt_algo.basic_ds import LinearDSConfig, LinearPointAttractorDS
from dt_algo.diffeomorphic_transform import (
    FlowGoalDiffeomorphism,
    FlowGoalDiffeomorphismConfig,
    PullbackGoalDiffeomorphicDS,
)
from franka_env.config import ControlConfig, DSConfig, StabilizationConfig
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
    """Track a Cartesian linear velocity DS using Pinocchio differential IK and joint PD."""

    def __init__(
        self,
        scene: FrankaScene,
        controller: JointPDController,
        control_config: ControlConfig,
        stabilization_config: StabilizationConfig,
        ds_config: DSConfig,
        overlay: ViewerOverlay,
    ):
        self.scene = scene
        self.controller = controller
        self.control_config = control_config
        self.config = stabilization_config
        self.ds_config = ds_config
        self.base_ds = LinearPointAttractorDS(
            LinearDSConfig(
                lambda_gain=ds_config.lambda_gain,
                eps=ds_config.eps,
            )
        )
        self.ds = self.base_ds
        self.overlay = overlay
        self.pin = None
        self.pin_model = None
        self.pin_data = None
        self.ee_frame_id = None
        self.ee_nominal_rotation = None

    def stabilize_to_target(
        self,
        target_pos: np.ndarray,
        viewer=None,
        planned_path: np.ndarray | None = None,
        actual_trace: np.ndarray | list[np.ndarray] | None = None,
    ) -> DSTrackingResult:
        if not self.config.enabled:
            current_pos = self.scene.ee_position()
            return DSTrackingResult(
                start_pos=current_pos.copy(),
                goal_pos=np.asarray(target_pos, dtype=np.float64).copy(),
                ds_path=np.asarray([current_pos.copy()]),
                ee_trace=np.asarray([current_pos.copy()]),
                final_state=self.scene.get_state(),
                converged=False,
            )

        self._ensure_pinocchio()
        if self.ds_config.joint_mode:
            return self._track_joint_ds_target(viewer, actual_trace)
        return self._track_ds_target(target_pos, viewer, planned_path, actual_trace)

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
            jac_arm = np.vstack(
                [
                    jac_full[:3, arm_idx],
                    self.config.ik_orientation_weight * jac_full[3:, arm_idx],
                ]
            )
            lhs = jac_arm @ jac_arm.T + self.config.ik_damping * np.eye(6)
            jac_pinv = jac_arm.T @ np.linalg.solve(lhs, np.eye(6))
            dq_task = jac_pinv @ err
            projector = np.eye(len(arm_idx)) - jac_pinv @ jac_arm
            dq_posture = self.config.ik_posture_gain * (self.scene.config.q_init - q[arm_idx])
            dq_arm = dq_task + projector @ dq_posture
            q[arm_idx] += self.config.ik_step * dq_arm
            q[arm_idx] = np.clip(q[arm_idx], q_arm_min, q_arm_max)

        return q

    def _track_ds_target(
        self,
        target_pos: np.ndarray,
        viewer,
        planned_path,
        actual_trace,
    ) -> DSTrackingResult:
        goal = np.asarray(target_pos, dtype=np.float64)
        dt = 1.0 / self.config.control_rate
        sim_dt = self.scene.model.opt.timestep
        sim_substeps = max(1, int(round(dt / sim_dt)))
        max_steps = max(1, int(self.config.max_duration * self.config.control_rate))
        start_pos = self.scene.ee_position()
        self.scene.set_target_position(start_pos)
        self.ds = self._make_tracking_ds(goal)
        ds_path = [start_pos.copy()]
        trace = [] if actual_trace is None else list(actual_trace)
        if not trace:
            trace.append(start_pos.copy())
        q_ref = self.scene.data.qpos[self.scene.ids.arm_qpos_idx].copy()
        converged = False

        print(
            f"  [linear DS + diff IK] goal={np.round(goal, 3)}  "
            f"control_rate={self.config.control_rate:.1f}Hz  max_steps={max_steps}  "
            f"max_speed={self.ds_config.max_speed:.3f}m/s"
        )
        if isinstance(self.ds, PullbackGoalDiffeomorphicDS):
            print(
                f"  [goal diffeo] base_goal={np.round(self.ds.base_goal, 3)}  "
                f"target_goal={np.round(self.ds.target_goal, 3)}  "
                f"radius={self.ds.diffeomorphism.radius:.3f}  "
                f"flow_steps={self.ds.diffeomorphism.integration_steps}"
            )
        for _ in range(max_steps):
            if viewer is not None and not viewer.is_running():
                break

            current_ee = self.scene.ee_position()
            ee_velocity = self._bounded_ds_velocity(current_ee, goal)
            desired_ee = current_ee + dt * ee_velocity
            ds_path.append(desired_ee.copy())
            self.scene.set_target_position(desired_ee)
            q_seed = self.scene.data.qpos.copy()
            q_seed[self.scene.ids.arm_qpos_idx] = q_ref
            q_ref = self.differential_ik_step(q_seed, ee_velocity, dt)

            for _ in range(sim_substeps):
                if viewer is not None and not viewer.is_running():
                    break
                step_t0 = time.time()
                self.controller.apply(q_ref)
                self.scene.step()
                trace.append(self.scene.ee_position())
                if viewer is not None:
                    draw_path = np.asarray(ds_path) if planned_path is None else planned_path
                    self.overlay.draw(
                        viewer,
                        planned_path=draw_path,
                        actual_trace=trace,
                        current_pos=self.scene.ee_position(),
                    )
                    viewer.sync()
                    remain = sim_dt / self.overlay.config.speed - (time.time() - step_t0)
                    if remain > 0:
                        time.sleep(remain)

            ee_dist = np.linalg.norm(goal - self.scene.ee_position())
            if ee_dist <= self.ds_config.convergence_tolerance:
                converged = True
                break

        q_hold = self.scene.data.qpos[self.scene.ids.arm_qpos_idx].copy()
        trace = self._hold(q_hold, viewer, np.asarray(ds_path), trace)
        return DSTrackingResult(
            start_pos=start_pos,
            goal_pos=goal,
            ds_path=np.asarray(ds_path),
            ee_trace=np.asarray(trace),
            final_state=self.scene.get_state(),
            converged=converged,
        )

    def _bounded_ds_velocity(self, position: np.ndarray, goal: np.ndarray) -> np.ndarray:
        velocity = self.ds.velocity(position, goal)
        speed = np.linalg.norm(velocity)
        if speed <= self.ds_config.max_speed:
            return velocity
        return velocity * (self.ds_config.max_speed / (speed + self.ds_config.eps))

    def _make_tracking_ds(self, target_goal: np.ndarray):
        if not self.ds_config.use_goal_diffeomorphism:
            return self.base_ds

        base_goal = self.ds_config.base_goal
        if base_goal is None:
            return self.base_ds

        base_goal = np.asarray(base_goal, dtype=np.float64)
        target_goal = np.asarray(target_goal, dtype=np.float64)
        if np.linalg.norm(base_goal - target_goal) <= self.ds_config.convergence_tolerance:
            return self.base_ds

        diffeo = FlowGoalDiffeomorphism(
            base_goal=base_goal,
            target_goal=target_goal,
            config=FlowGoalDiffeomorphismConfig(
                radius=self.ds_config.goal_warp_radius,
                flow_time=self.ds_config.goal_flow_time,
                integration_steps=self.ds_config.goal_flow_steps,
                eps=self.ds_config.eps,
            ),
        )
        return PullbackGoalDiffeomorphicDS(self.base_ds, diffeo)

    def _make_joint_tracking_ds(self, target_q: np.ndarray):
        target_q = np.asarray(target_q, dtype=np.float64)
        if not self.ds_config.use_joint_diffeomorphism:
            return self.base_ds

        base_q = self.ds_config.base_q
        if base_q is None:
            return self.base_ds

        base_q = np.asarray(base_q, dtype=np.float64)
        if np.linalg.norm(base_q - target_q) <= self.ds_config.joint_convergence_tolerance:
            return self.base_ds

        diffeo = FlowGoalDiffeomorphism(
            base_goal=base_q,
            target_goal=target_q,
            config=FlowGoalDiffeomorphismConfig(
                radius=self.ds_config.joint_warp_radius,
                flow_time=self.ds_config.goal_flow_time,
                integration_steps=self.ds_config.goal_flow_steps,
                eps=self.ds_config.eps,
            ),
        )
        return PullbackGoalDiffeomorphicDS(self.base_ds, diffeo)

    def _bounded_joint_velocity(self, q: np.ndarray, target_q: np.ndarray) -> np.ndarray:
        velocity = self.ds.velocity(q, target_q)
        speed = np.linalg.norm(velocity)
        if speed <= self.ds_config.max_joint_speed:
            return velocity
        return velocity * (self.ds_config.max_joint_speed / (speed + self.ds_config.eps))

    def _track_joint_ds_target(self, viewer, actual_trace) -> DSTrackingResult:
        if self.ds_config.target_q is None:
            raise ValueError("joint_mode requires ds_config.target_q to be set.")
        target_q = np.asarray(self.ds_config.target_q, dtype=np.float64)
        arm_idx = self.scene.ids.arm_qpos_idx
        q_min = self.scene.model.jnt_range[: self.scene.model.njnt, 0][: len(arm_idx)]
        q_max = self.scene.model.jnt_range[: self.scene.model.njnt, 1][: len(arm_idx)]

        dt = 1.0 / self.config.control_rate
        sim_dt = self.scene.model.opt.timestep
        sim_substeps = max(1, int(round(dt / sim_dt)))
        max_steps = max(1, int(self.config.max_duration * self.config.control_rate))

        self.ds = self._make_joint_tracking_ds(target_q)
        start_pos = self.scene.ee_position()
        start_q = self.scene.data.qpos[arm_idx].copy()
        q_ref = start_q.copy()
        self.overlay.prepare_pose_ghosts(start_q, target_q)

        ee_path = [start_pos.copy()]
        q_path = [start_q.copy()]
        trace = [] if actual_trace is None else list(actual_trace)
        if not trace:
            trace.append(start_pos.copy())
        q_trace = [start_q.copy()]
        converged = False

        print(
            f"  [joint DS] target_q={np.round(target_q, 3)}  "
            f"control_rate={self.config.control_rate:.1f}Hz  max_steps={max_steps}  "
            f"max_joint_speed={self.ds_config.max_joint_speed:.3f}rad/s"
        )
        if isinstance(self.ds, PullbackGoalDiffeomorphicDS):
            print(
                f"  [joint diffeo] base_q={np.round(self.ds.base_goal, 3)}  "
                f"target_q={np.round(self.ds.target_goal, 3)}  "
                f"radius={self.ds.diffeomorphism.radius:.3f}rad  "
                f"flow_steps={self.ds.diffeomorphism.integration_steps}"
            )

        for _ in range(max_steps):
            if viewer is not None and not viewer.is_running():
                break

            # Integrate the joint-space DS as a reference rollout (Euler), then let
            # the PD controller chase q_ref. The reference must accumulate from its
            # previous value rather than from the lagging measured position.
            q_dot = self._bounded_joint_velocity(q_ref, target_q)
            q_ref = np.clip(q_ref + dt * q_dot, q_min, q_max)
            q_path.append(q_ref.copy())
            ee_path.append(self.scene.ee_position().copy())

            for _ in range(sim_substeps):
                if viewer is not None and not viewer.is_running():
                    break
                step_t0 = time.time()
                self.controller.apply(q_ref)
                self.scene.step()
                trace.append(self.scene.ee_position())
                q_trace.append(self.scene.data.qpos[arm_idx].copy())
                if viewer is not None:
                    self.overlay.draw_pose_ghosts(viewer)
                    viewer.sync()
                    remain = sim_dt / self.overlay.config.speed - (time.time() - step_t0)
                    if remain > 0:
                        time.sleep(remain)

            joint_dist = np.linalg.norm(target_q - self.scene.data.qpos[arm_idx])
            if joint_dist <= self.ds_config.joint_convergence_tolerance:
                converged = True
                break

        q_hold = self.scene.data.qpos[arm_idx].copy()
        trace = self._hold(q_hold, viewer, np.asarray(ee_path), trace)
        return DSTrackingResult(
            start_pos=start_pos,
            goal_pos=self.scene.ee_position(),
            ds_path=np.asarray(ee_path),
            ee_trace=np.asarray(trace),
            final_state=self.scene.get_state(),
            converged=converged,
            q_path=np.asarray(q_path),
            q_trace=np.asarray(q_trace),
            target_q=target_q,
        )

    def differential_ik_step(self, q_seed: np.ndarray, ee_velocity: np.ndarray, dt: float) -> np.ndarray:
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
        jac_arm = np.vstack(
            [
                jac_full[:3, arm_idx],
                self.config.ik_orientation_weight * jac_full[3:, arm_idx],
            ]
        )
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
            if viewer is not None:
                if self.ds_config.joint_mode:
                    self.overlay.draw_pose_ghosts(viewer)
                else:
                    self.overlay.draw(
                        viewer,
                        planned_path=planned_path,
                        actual_trace=trace,
                        current_pos=self.scene.ee_position(),
                    )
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
                "Pinocchio import failed. The current environment cannot import pinocchio. "
                "ROS Python paths can shadow the conda Pinocchio package; check PYTHONPATH/sys.path."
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
