"""Diffeomorphic augmentation of demonstrations.

Given a single demonstration that converges to ``base_goal``, warp it via a
goal-relocation diffeomorphism so it converges to a new goal while preserving the
demonstration's shape and the system's stability. This is the building block for
generating an augmented dataset (e.g. to train imitation learning).

Dimension-agnostic: works for task-space (3D) or joint-space (7D) demonstrations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dt_algo.diffeomorphic_transform import (
    FiniteTubeGoalDiffeomorphism,
    FiniteTubeGoalDiffeomorphismConfig,
    FlowGoalDiffeomorphism,
    FlowGoalDiffeomorphismConfig,
)


@dataclass
class WarpedDemonstration:
    states: np.ndarray
    velocities: np.ndarray | None
    base_goal: np.ndarray
    new_goal: np.ndarray


class DiffeomorphicAugmenter:
    """Warps demonstrations onto new goals using FlowGoalDiffeomorphism.

    ψ maps the (new) target manifold to the base manifold with
    ψ(new_goal) = base_goal, so ψ⁻¹ maps a base demonstration onto the manifold
    that converges to ``new_goal``. Positions warp by ψ⁻¹; velocities by the
    inverse Jacobian J_ψ(ψ⁻¹(x))⁻¹.
    """

    def __init__(
        self,
        warp_radius: float = 0.6,
        flow_time: float = 1.0,
        flow_steps: int = 24,
        eps: float = 1e-12,
        diffeomorphism_type: str = "finite_tube",
        parallel_margin: float = 0.4,
    ):
        self.warp_radius = warp_radius
        self.flow_time = flow_time
        self.flow_steps = flow_steps
        self.eps = eps
        self.diffeomorphism_type = diffeomorphism_type
        self.parallel_margin = parallel_margin

    def _diffeomorphism(self, base_goal: np.ndarray, new_goal: np.ndarray) -> FlowGoalDiffeomorphism:
        base_goal = np.asarray(base_goal, dtype=np.float64)
        new_goal = np.asarray(new_goal, dtype=np.float64)
        if self.diffeomorphism_type == "flow_tube":
            return FlowGoalDiffeomorphism(
                base_goal=base_goal,
                target_goal=new_goal,
                config=FlowGoalDiffeomorphismConfig(
                    radius=self.warp_radius,
                    flow_time=self.flow_time,
                    integration_steps=self.flow_steps,
                    eps=self.eps,
                ),
            )
        if self.diffeomorphism_type == "finite_tube":
            return FiniteTubeGoalDiffeomorphism(
                base_goal=base_goal,
                target_goal=new_goal,
                config=FiniteTubeGoalDiffeomorphismConfig(
                    radius=self.warp_radius,
                    parallel_margin=self.parallel_margin,
                    flow_time=self.flow_time,
                    integration_steps=self.flow_steps,
                    eps=self.eps,
                ),
            )
        raise ValueError(f"Unknown diffeomorphism_type: {self.diffeomorphism_type!r}")

    def augment(
        self,
        demo_states: np.ndarray,
        base_goal: np.ndarray,
        new_goal: np.ndarray,
        demo_velocities: np.ndarray | None = None,
    ) -> WarpedDemonstration:
        diffeo = self._diffeomorphism(base_goal, new_goal)
        demo_states = np.asarray(demo_states, dtype=np.float64)
        warped_states = np.empty_like(demo_states)
        warped_velocities = None if demo_velocities is None else np.empty_like(demo_velocities)

        for i, state in enumerate(demo_states):
            warped = diffeo.inverse(state)
            warped_states[i] = warped
            if demo_velocities is not None:
                jac = diffeo.jacobian(warped)
                warped_velocities[i] = np.linalg.solve(jac, demo_velocities[i])

        return WarpedDemonstration(
            states=warped_states,
            velocities=warped_velocities,
            base_goal=np.asarray(base_goal, dtype=np.float64),
            new_goal=np.asarray(new_goal, dtype=np.float64),
        )

    def augment_many(
        self,
        demo_states: np.ndarray,
        base_goal: np.ndarray,
        new_goals,
        demo_velocities: np.ndarray | None = None,
    ) -> list[WarpedDemonstration]:
        return [self.augment(demo_states, base_goal, g, demo_velocities) for g in new_goals]
