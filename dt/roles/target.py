from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dt.core.demonstration import Demonstration
from dt.core.flow import FlowDiffeomorphism, IdentityDiffeomorphism
from dt.core.transform import RoleContext


@dataclass(frozen=True)
class TargetRelocationConfig:
    radius: float = 0.6
    parallel_margin: float = 0.4
    flow_time: float = 1.0
    integration_steps: int = 24
    finite_tube: bool = True
    eps: float = 1e-12


class TargetRelocationDT(FlowDiffeomorphism):
    """Move an equilibrium from ``base_goal`` to ``target_goal``.

    The forward map follows the convention used by the pullback DS:
    ``forward(target_goal) == base_goal``. Therefore the inverse map moves a
    base-goal trajectory onto a trajectory that converges to ``target_goal``.
    """

    def __init__(
        self,
        base_goal: np.ndarray,
        target_goal: np.ndarray,
        config: TargetRelocationConfig | None = None,
    ):
        self.base_goal = np.asarray(base_goal, dtype=np.float64)
        self.target_goal = np.asarray(target_goal, dtype=np.float64)
        if self.base_goal.shape != self.target_goal.shape:
            raise ValueError("base_goal and target_goal must have the same shape.")
        self.config = config or TargetRelocationConfig()
        if self.config.radius <= 0:
            raise ValueError("radius must be positive.")
        if self.config.parallel_margin <= 0:
            raise ValueError("parallel_margin must be positive.")
        super().__init__(
            dim=self.base_goal.shape[0],
            flow_time=self.config.flow_time,
            integration_steps=self.config.integration_steps,
        )
        self.radius = self.config.radius
        self.parallel_margin = self.config.parallel_margin
        self.displacement = self.base_goal - self.target_goal
        self.distance = float(np.linalg.norm(self.displacement))
        if self.distance <= self.config.eps:
            self.direction = np.zeros_like(self.displacement)
            self.centerline_speed = 0.0
        else:
            self.direction = self.displacement / self.distance
            self.centerline_speed = self.distance / self.flow_time

    @staticmethod
    def maybe(
        base_goal: np.ndarray,
        target_goal: np.ndarray,
        config: TargetRelocationConfig | None = None,
    ):
        cfg = config or TargetRelocationConfig()
        base_goal = np.asarray(base_goal, dtype=np.float64)
        target_goal = np.asarray(target_goal, dtype=np.float64)
        if np.linalg.norm(base_goal - target_goal) <= cfg.eps:
            return IdentityDiffeomorphism(base_goal.shape[0])
        return TargetRelocationDT(base_goal, target_goal, cfg)

    def vector_field(self, y: np.ndarray) -> np.ndarray:
        if self.centerline_speed == 0.0:
            return np.zeros(self.dim, dtype=np.float64)
        weight, _ = self._weight_and_gradient(np.asarray(y, dtype=np.float64))
        return self.centerline_speed * weight * self.direction

    def vector_field_jacobian(self, y: np.ndarray) -> np.ndarray:
        if self.centerline_speed == 0.0:
            return np.zeros((self.dim, self.dim), dtype=np.float64)
        _, grad_weight = self._weight_and_gradient(np.asarray(y, dtype=np.float64))
        return np.outer(self.centerline_speed * self.direction, grad_weight)

    def _weight_and_gradient(self, y: np.ndarray) -> tuple[float, np.ndarray]:
        perp = self._perpendicular_offset(y)
        perp_weight = float(np.exp(-(perp @ perp) / (self.radius * self.radius)))
        grad_perp = perp_weight * (-2.0 / (self.radius * self.radius)) * perp
        if not self.config.finite_tube:
            return perp_weight, grad_perp

        parallel = float((y - self.target_goal) @ self.direction)
        par_weight, d_par = self._parallel_weight_and_derivative(parallel)
        weight = perp_weight * par_weight
        grad = par_weight * grad_perp + perp_weight * d_par * self.direction
        return weight, grad

    def _perpendicular_offset(self, y: np.ndarray) -> np.ndarray:
        offset = y - self.target_goal
        parallel = float(offset @ self.direction)
        return offset - parallel * self.direction

    def _parallel_weight_and_derivative(self, s: float) -> tuple[float, float]:
        if s < 0.0:
            return self._gaussian_tail(s)
        if s > self.distance:
            return self._gaussian_tail(s - self.distance)
        return 1.0, 0.0

    def _gaussian_tail(self, offset: float) -> tuple[float, float]:
        margin = self.parallel_margin
        weight = float(np.exp(-((offset / margin) ** 2)))
        derivative = weight * (-2.0 * offset / (margin * margin))
        return weight, derivative


def relocate_demo_goal(demo: Demonstration, new_goal: np.ndarray, config: TargetRelocationConfig) -> Demonstration:
    diffeo = TargetRelocationDT(
        base_goal=demo.q[-1],
        target_goal=np.asarray(new_goal, dtype=np.float64),
        config=config,
    )
    q = np.empty_like(demo.q)
    qd = np.empty_like(demo.qd)
    for i, state in enumerate(demo.q):
        warped = diffeo.inverse(state)
        q[i] = warped
        jac = diffeo.jacobian(warped)
        qd[i] = np.linalg.solve(jac, demo.qd[i])
    return Demonstration(q=q, qd=qd, u=qd.copy(), g=demo.g.copy(), dt=demo.dt, events=dict(demo.events))


@dataclass(frozen=True)
class TargetRelocationOfflineDT:
    target_goal: np.ndarray
    config: TargetRelocationConfig
    name: str = "target"

    def apply(self, demo: Demonstration) -> list[Demonstration]:
        return [relocate_demo_goal(demo, self.target_goal, self.config)]


@dataclass(frozen=True)
class TargetRelocationRole:
    config: TargetRelocationConfig
    enabled: bool = True
    name: str = "target"

    def build(
        self,
        demo: Demonstration,
        *,
        target_goal: np.ndarray | None = None,
        context: RoleContext,
    ) -> TargetRelocationOfflineDT | None:
        if not self.enabled:
            return None
        if target_goal is None:
            raise ValueError("target_goal is required for TargetRelocationRole")
        return TargetRelocationOfflineDT(np.asarray(target_goal, dtype=np.float64), self.config)
