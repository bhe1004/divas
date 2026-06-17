"""Algorithm layer: a stable DS (optionally warped by a diffeomorphic transform)
that maps an observation to a velocity action.

Pure computation — no MuJoCo. The environment decides how to apply the action.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dt_algo.basic_ds import LinearDSConfig, LinearPointAttractorDS
from dt_algo.diffeomorphic_transform import (
    FiniteTubeGoalDiffeomorphism,
    FiniteTubeGoalDiffeomorphismConfig,
    FlowGoalDiffeomorphism,
    FlowGoalDiffeomorphismConfig,
    PullbackGoalDiffeomorphicDS,
)

JOINT = "joint"
TASK = "task"
FLOW_TUBE = "flow_tube"
FINITE_TUBE = "finite_tube"


@dataclass
class Action:
    """A velocity command in the DS's native space (``joint`` -> q̇, ``task`` -> ẋ)."""

    space: str
    velocity: np.ndarray


class DSAlgorithm:
    def __init__(self, config):
        self.config = config
        self.mode = config.mode
        if self.mode not in (JOINT, TASK):
            raise ValueError(f"Unknown algorithm mode: {self.mode!r}")
        self.base_ds = LinearPointAttractorDS(
            LinearDSConfig(lambda_gain=config.lambda_gain, eps=config.eps)
        )
        self.ds, self.goal = self._build_ds()

    # ------------------------------------------------------------------ #
    def _build_ds(self):
        c = self.config
        if self.mode == JOINT:
            base, target = c.base_q, c.target_q
            use_diffeo = c.joint_use_diffeomorphism
            kind = c.joint_diffeomorphism_type
            radius = c.joint_warp_radius
            parallel_margin = c.joint_parallel_margin
            flow_time, flow_steps = c.joint_flow_time, c.joint_flow_steps
            tol = c.joint_tolerance
        else:
            base, target = c.base_goal, c.target_goal
            use_diffeo = c.task_use_diffeomorphism
            kind = c.task_diffeomorphism_type
            radius = c.task_warp_radius
            parallel_margin = c.task_parallel_margin
            flow_time, flow_steps = c.task_flow_time, c.task_flow_steps
            tol = c.task_tolerance

        if use_diffeo and np.linalg.norm(base - target) > tol:
            diffeo = self._make_diffeomorphism(
                kind=kind,
                base=base,
                target=target,
                radius=radius,
                parallel_margin=parallel_margin,
                flow_time=flow_time,
                flow_steps=flow_steps,
            )
            # Warp the base DS (equilibrium = base) so it converges to target.
            return PullbackGoalDiffeomorphicDS(self.base_ds, diffeo), target
        # No diffeomorphism: plain base DS converging to its own equilibrium `base`.
        return self.base_ds, base

    def _make_diffeomorphism(
        self,
        kind: str,
        base: np.ndarray,
        target: np.ndarray,
        radius: float,
        parallel_margin: float,
        flow_time: float,
        flow_steps: int,
    ):
        if kind == FLOW_TUBE:
            return FlowGoalDiffeomorphism(
                base_goal=base,
                target_goal=target,
                config=FlowGoalDiffeomorphismConfig(
                    radius=radius,
                    flow_time=flow_time,
                    integration_steps=flow_steps,
                    eps=self.config.eps,
                ),
            )
        if kind == FINITE_TUBE:
            return FiniteTubeGoalDiffeomorphism(
                base_goal=base,
                target_goal=target,
                config=FiniteTubeGoalDiffeomorphismConfig(
                    radius=radius,
                    parallel_margin=parallel_margin,
                    flow_time=flow_time,
                    integration_steps=flow_steps,
                    eps=self.config.eps,
                ),
            )
        raise ValueError(f"Unknown diffeomorphism_type: {kind!r}")

    # ------------------------------------------------------------------ #
    @property
    def uses_diffeomorphism(self) -> bool:
        return isinstance(self.ds, PullbackGoalDiffeomorphicDS)

    @property
    def max_velocity(self) -> float:
        return self.config.max_joint_speed if self.mode == JOINT else self.config.max_speed

    @property
    def tolerance(self) -> float:
        return self.config.joint_tolerance if self.mode == JOINT else self.config.task_tolerance

    def _state(self, obs) -> np.ndarray:
        return obs.joint_position if self.mode == JOINT else obs.ee_position

    def reset(self, obs) -> None:
        # Stateless DS; hook kept for future stateful policies.
        return None

    def act(self, obs) -> Action:
        state = self._state(obs)
        velocity = self.ds.velocity(state, self.goal)
        velocity = self._bound(velocity)
        return Action(space=self.mode, velocity=velocity)

    def is_done(self, obs) -> bool:
        return float(np.linalg.norm(self.goal - self._state(obs))) <= self.tolerance

    def _bound(self, velocity: np.ndarray) -> np.ndarray:
        speed = float(np.linalg.norm(velocity))
        vmax = self.max_velocity
        if speed <= vmax:
            return velocity
        return velocity * (vmax / (speed + self.config.eps))
