"""Environment layer: applies algorithm actions to the MuJoCo simulation and
returns observations. Owns the scene, PD controller, kinematics, and viewer
overlay. Mirrors the original per-step control loops (task & joint) exactly.
"""
from __future__ import annotations

import time

import numpy as np

from franka_env.control.joint_pd import JointPDController
from franka_env.control.kinematics import PinocchioKinematics
from franka_env.env.franka_scene import FrankaScene
from franka_env.env.mujoco_viewer import ViewerOverlay
from franka_env.observation import Observer


class FrankaEnvironment:
    JOINT = "joint"
    TASK = "task"

    def __init__(self, env_config, observation_config, mode: str):
        self.config = env_config
        self.mode = mode
        self.scene = FrankaScene(env_config.robot, obstacles=env_config.obstacles)
        self.controller = JointPDController(self.scene, env_config.control)
        self.kinematics = PinocchioKinematics(
            self.scene, env_config.stabilization, env_config.pinocchio_xml_name
        )
        self.overlay = ViewerOverlay(self.scene, env_config.viewer)
        self.observer = Observer(self.scene, observation_config)

        self.control_rate = env_config.stabilization.control_rate
        self.dt = 1.0 / self.control_rate
        self.sim_dt = self.scene.model.opt.timestep
        self.sim_substeps = max(1, int(round(self.dt / self.sim_dt)))
        self.hold_seconds = env_config.stabilization.hold_seconds

        self.arm_idx = self.scene.ids.arm_qpos_idx
        ranges = self.scene.model.jnt_range[: self.scene.model.njnt]
        self.q_min = ranges[: len(self.arm_idx), 0]
        self.q_max = ranges[: len(self.arm_idx), 1]

        self.viewer = None
        self.q_ref = None
        self._reset_buffers()

    # ------------------------------------------------------------------ #
    # Viewer wiring (main owns the launch_passive context)
    # ------------------------------------------------------------------ #
    def set_viewer(self, viewer) -> None:
        self.viewer = viewer
        if viewer is not None:
            self.overlay.configure_camera(viewer)

    def viewer_running(self) -> bool:
        return self.viewer is None or self.viewer.is_running()

    def prepare_ghosts(self, start_q, goal_q) -> None:
        self.overlay.prepare_pose_ghosts(start_q, goal_q)

    # ------------------------------------------------------------------ #
    def _reset_buffers(self) -> None:
        self._ee_path: list[np.ndarray] = []
        self._ee_trace: list[np.ndarray] = []
        self._q_path: list[np.ndarray] = []
        self._q_trace: list[np.ndarray] = []
        self._start_pos = None
        self._start_q = None

    def reset_to_ee(self, ee_position: np.ndarray):
        """Place the EE at ``ee_position`` via IK, reset state, return Observation."""
        self.kinematics.ensure()
        q_seed = self.scene.data.qpos.copy()
        q_seed[self.arm_idx] = self.scene.config.q_init
        q_goal = self.kinematics.solve_ik(q_seed, np.asarray(ee_position, dtype=np.float64))
        self.scene.reset(q_goal[self.arm_idx])
        actual = self.scene.ee_position()
        self.scene.set_target_position(actual)

        self.q_ref = self.scene.data.qpos[self.arm_idx].copy()
        self._reset_buffers()
        self._start_pos = actual.copy()
        self._start_q = self.q_ref.copy()
        self._ee_path.append(actual.copy())
        self._ee_trace.append(actual.copy())
        self._q_path.append(self.q_ref.copy())
        self._q_trace.append(self.q_ref.copy())
        return self.observer.observe()

    # ------------------------------------------------------------------ #
    def step(self, space: str, velocity: np.ndarray):
        velocity = np.asarray(velocity, dtype=np.float64)
        if space == self.JOINT:
            self.q_ref = np.clip(self.q_ref + self.dt * velocity, self.q_min, self.q_max)
            self._q_path.append(self.q_ref.copy())
            self._ee_path.append(self.scene.ee_position().copy())
        elif space == self.TASK:
            current_ee = self.scene.ee_position()
            desired_ee = current_ee + self.dt * velocity
            self._ee_path.append(desired_ee.copy())
            self.scene.set_target_position(desired_ee)
            q_seed = self.scene.data.qpos.copy()
            q_seed[self.arm_idx] = self.q_ref
            self.q_ref = self.kinematics.differential_ik_step(q_seed, velocity, self.dt)
            self._q_path.append(self.q_ref.copy())
        else:
            raise ValueError(f"Unknown action space: {space!r}")

        self._simulate(self.q_ref)
        return self.observer.observe()

    def hold(self):
        if self.q_ref is None:
            return
        hold_steps = max(1, int(round(self.hold_seconds / self.sim_dt)))
        self._simulate(self.q_ref, n_substeps=hold_steps)

    # ------------------------------------------------------------------ #
    def _simulate(self, q_ref, n_substeps: int | None = None) -> None:
        n_substeps = self.sim_substeps if n_substeps is None else n_substeps
        for _ in range(n_substeps):
            if self.viewer is not None and not self.viewer.is_running():
                break
            step_t0 = time.time()
            self.controller.apply(q_ref)
            self.scene.step()
            self._ee_trace.append(self.scene.ee_position())
            self._q_trace.append(self.scene.data.qpos[self.arm_idx].copy())
            if self.viewer is not None:
                self._render()
                self.viewer.sync()
                remain = self.sim_dt / self.overlay.config.speed - (time.time() - step_t0)
                if remain > 0:
                    time.sleep(remain)

    def _render(self) -> None:
        if self.mode == self.JOINT:
            self.overlay.draw_pose_ghosts(self.viewer)
        else:
            self.overlay.draw(
                self.viewer,
                planned_path=np.asarray(self._ee_path),
                actual_trace=self._ee_trace,
                current_pos=self.scene.ee_position(),
            )

    # ------------------------------------------------------------------ #
    def trajectory(self) -> dict:
        return {
            "start_pos": self._start_pos,
            "start_q": self._start_q,
            "ee_path": np.asarray(self._ee_path),
            "ee_trace": np.asarray(self._ee_trace),
            "q_path": np.asarray(self._q_path),
            "q_trace": np.asarray(self._q_trace),
            "final_ee": self.scene.ee_position(),
        }
