from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dt.core.demonstration import Demonstration
from dt.offline.config import OfflineTargetConfig


@dataclass
class TargetSet:
    q_goals: list[np.ndarray]
    ee_goals: np.ndarray


def sample_uniform_goal_offsets(
    rng: np.random.Generator,
    n_goals: int,
    offset_min_xyz: np.ndarray,
    offset_max_xyz: np.ndarray,
    spread_scale: float = 1.0,
) -> np.ndarray:
    low = float(spread_scale) * np.asarray(offset_min_xyz, dtype=np.float64)
    high = float(spread_scale) * np.asarray(offset_max_xyz, dtype=np.float64)
    if np.any(low > high):
        raise ValueError("goal offset range must satisfy min <= max for every axis.")
    return rng.uniform(low=low, high=high, size=(int(n_goals), 3))


def ik_arm(kin, scene, ee_pos, seed_arm) -> np.ndarray:
    q_seed = scene.data.qpos.copy()
    q_seed[scene.ids.arm_qpos_idx] = seed_arm
    full = kin.solve_ik(q_seed, np.asarray(ee_pos, dtype=np.float64))
    return full[scene.ids.arm_qpos_idx].copy()


class WorkspaceTargetBuilder:
    def __init__(self, config: OfflineTargetConfig, seed_arm: np.ndarray):
        self.config = config
        self.seed_arm = np.asarray(seed_arm, dtype=np.float64)

    def build(self, demo: Demonstration, ee_goal: np.ndarray, kin, scene, rng: np.random.Generator) -> TargetSet:
        if not self.config.enabled:
            return TargetSet(q_goals=[demo.goal], ee_goals=np.asarray([ee_goal], dtype=np.float64))

        q_goals: list[np.ndarray] = []
        ee_goals: list[np.ndarray] = []
        offsets = sample_uniform_goal_offsets(
            rng,
            self.config.n_goals,
            self.config.offset_min_xyz,
            self.config.offset_max_xyz,
            self.config.spread_scale,
        )
        for offset in offsets:
            target_ee = np.asarray(ee_goal, dtype=np.float64) + offset
            q_goals.append(ik_arm(kin, scene, target_ee, seed_arm=self.seed_arm))
            ee_goals.append(target_ee)
        return TargetSet(q_goals=q_goals, ee_goals=np.asarray(ee_goals, dtype=np.float64))
