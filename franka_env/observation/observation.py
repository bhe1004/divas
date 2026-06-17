"""Structured observation extraction from the MuJoCo scene.

The Observer reads everything that may be useful for later analysis or for
exporting demonstrations (e.g. to LeRobot), independent of what the control
algorithm currently consumes. Fields can be toggled via ObservationConfig.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class Observation:
    time: float | None = None
    joint_position: np.ndarray | None = None
    joint_velocity: np.ndarray | None = None
    ee_position: np.ndarray | None = None
    ee_quaternion: np.ndarray | None = None
    ee_linear_velocity: np.ndarray | None = None
    ee_angular_velocity: np.ndarray | None = None
    target_position: np.ndarray | None = None
    obstacles: list[dict] | None = None

    def to_feature_dict(self, prefix: str = "observation") -> dict:
        """Flat, named-array view (LeRobot-friendly).

        ``observation.state`` is the canonical proprioceptive vector (joint
        positions); other quantities are exposed under namespaced keys so a future
        LeRobot dataset writer can map them to features directly.
        """
        out: dict = {}
        if self.time is not None:
            out["timestamp"] = float(self.time)
        if self.joint_position is not None:
            out[f"{prefix}.state"] = np.asarray(self.joint_position)
            out[f"{prefix}.joint_position"] = np.asarray(self.joint_position)
        if self.joint_velocity is not None:
            out[f"{prefix}.joint_velocity"] = np.asarray(self.joint_velocity)
        if self.ee_position is not None:
            out[f"{prefix}.ee_position"] = np.asarray(self.ee_position)
        if self.ee_quaternion is not None:
            out[f"{prefix}.ee_quaternion"] = np.asarray(self.ee_quaternion)
        if self.ee_linear_velocity is not None:
            out[f"{prefix}.ee_linear_velocity"] = np.asarray(self.ee_linear_velocity)
        if self.ee_angular_velocity is not None:
            out[f"{prefix}.ee_angular_velocity"] = np.asarray(self.ee_angular_velocity)
        if self.target_position is not None:
            out[f"{prefix}.target_position"] = np.asarray(self.target_position)
        if self.obstacles is not None:
            out[f"{prefix}.obstacle_positions"] = (
                np.asarray([o["position"] for o in self.obstacles], dtype=np.float64)
                if self.obstacles
                else np.zeros((0, 3), dtype=np.float64)
            )
        return out


class Observer:
    """Builds an Observation from a FrankaScene according to ObservationConfig."""

    def __init__(self, scene, config):
        self.scene = scene
        self.config = config

    def observe(self) -> Observation:
        scene = self.scene
        data = scene.data
        ids = scene.ids
        cfg = self.config
        obs = Observation()

        if cfg.time:
            obs.time = float(data.time)
        if cfg.joint_position:
            obs.joint_position = data.qpos[ids.arm_qpos_idx].copy()
        if cfg.joint_velocity:
            obs.joint_velocity = data.qvel[ids.arm_dof_idx].copy()
        if cfg.ee_pose:
            obs.ee_position = data.xpos[ids.ee_body_id].copy()
            obs.ee_quaternion = data.xquat[ids.ee_body_id].copy()
        if cfg.ee_velocity:
            vel6 = np.zeros(6, dtype=np.float64)
            mujoco.mj_objectVelocity(
                scene.model, data, mujoco.mjtObj.mjOBJ_BODY, ids.ee_body_id, vel6, 0
            )
            obs.ee_angular_velocity = vel6[:3].copy()
            obs.ee_linear_velocity = vel6[3:].copy()
        if cfg.target:
            obs.target_position = data.xpos[ids.target_body_id].copy()
        if cfg.obstacles:
            obs.obstacles = scene.obstacle_states()
        return obs
