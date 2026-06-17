import time
from dataclasses import dataclass

import mujoco
import numpy as np

from franka_env.config import ControlConfig, ViewerConfig
from franka_env.control.joint_pd import JointPDController
from franka_env.env.franka_scene import FrankaScene
from franka_env.env.robot_state import RobotState
from franka_env.env.mujoco_viewer import ViewerOverlay


@dataclass
class ReplayResult:
    actual_ee_trace: np.ndarray
    final_state: RobotState


class TrajectoryReplayer:
    """Executes planned joint targets in the real MuJoCo simulation data."""

    def __init__(
        self,
        scene: FrankaScene,
        controller: JointPDController,
        control_config: ControlConfig,
        viewer_config: ViewerConfig,
    ):
        self.scene = scene
        self.controller = controller
        self.control_config = control_config
        self.viewer_config = viewer_config
        self.overlay = ViewerOverlay(scene, viewer_config)

    def replay(
        self,
        state: RobotState,
        joint_targets: np.ndarray,
        target_pos: np.ndarray,
        viewer=None,
        planned_path: np.ndarray | None = None,
        label: str = "Replay",
    ) -> ReplayResult:
        self.scene.set_target_position(target_pos)
        self.scene.set_state(state)
        self.scene.data.ctrl[:] = 0.0
        self.scene.forward()
        actual_trace = [self.scene.ee_position()]
        sim_dt = self.scene.model.opt.timestep

        if viewer is not None:
            print(f"  [{label}]", end="  ", flush=True)
            self._pause(viewer, planned_path, actual_trace, 0.8)

        for q_des in joint_targets:
            if viewer is not None and not viewer.is_running():
                break
            for _ in range(self.control_config.substeps):
                self.controller.apply(q_des)
                step_t0 = time.time()
                self.scene.step()
                actual_trace.append(self.scene.ee_position())
                if viewer is not None:
                    self.overlay.draw(
                        viewer,
                        planned_path=planned_path,
                        actual_trace=actual_trace,
                        current_pos=self.scene.ee_position(),
                    )
                    viewer.sync()
                    remain = sim_dt / self.viewer_config.speed - (time.time() - step_t0)
                    if remain > 0:
                        time.sleep(remain)

        final_ee = self.scene.ee_position()
        if viewer is not None:
            target_dist = np.linalg.norm(final_ee - target_pos)
            if planned_path is None:
                print(f"EE={np.round(final_ee, 3)}  dist={target_dist * 100:.2f}cm")
            else:
                path_err = np.linalg.norm(final_ee - planned_path[-1])
                print(
                    f"EE={np.round(final_ee, 3)}  "
                    f"target_dist={target_dist * 100:.2f}cm  path_end_err={path_err * 100:.2f}cm"
                )

        self.hold_current(self.control_config.hold_seconds, viewer, planned_path, actual_trace)
        return ReplayResult(np.asarray(actual_trace), self.scene.get_state())

    def hold_current(
        self,
        duration_s: float,
        viewer=None,
        planned_path: np.ndarray | None = None,
        actual_trace: list[np.ndarray] | None = None,
    ) -> None:
        q_hold = self.scene.data.qpos[self.scene.ids.arm_qpos_idx].copy()
        sim_dt = self.scene.model.opt.timestep
        end_time = time.time() + duration_s
        while time.time() < end_time:
            if viewer is not None and not viewer.is_running():
                break
            self.controller.apply(q_hold)
            mujoco.mj_step(self.scene.model, self.scene.data)
            if viewer is not None:
                self.overlay.draw(
                    viewer,
                    planned_path=planned_path,
                    actual_trace=actual_trace,
                    current_pos=self.scene.ee_position(),
                )
                viewer.sync()
                time.sleep(sim_dt)

    def _pause(self, viewer, planned_path, actual_trace, seconds: float) -> None:
        sim_dt = self.scene.model.opt.timestep
        end_time = time.time() + seconds
        while time.time() < end_time and viewer.is_running():
            self.scene.step()
            self.overlay.draw(
                viewer,
                planned_path=planned_path,
                actual_trace=actual_trace,
                current_pos=self.scene.ee_position(),
            )
            viewer.sync()
            time.sleep(sim_dt)
