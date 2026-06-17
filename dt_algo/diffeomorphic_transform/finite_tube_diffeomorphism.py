from dataclasses import dataclass

import numpy as np

from dt_algo.diffeomorphic_transform.goal_diffeomorphism import (
    FlowGoalDiffeomorphism,
    FlowGoalDiffeomorphismConfig,
)


@dataclass(frozen=True)
class FiniteTubeGoalDiffeomorphismConfig(FlowGoalDiffeomorphismConfig):
    parallel_margin: float = 0.4


class FiniteTubeGoalDiffeomorphism(FlowGoalDiffeomorphism):
    """Flow DT with a finite tube around the target-to-base segment.

    The inherited infinite tube weights only the perpendicular distance to the
    target->base line. This finite variant also gates the field along the
    centerline: the segment from target_goal to base_goal keeps full weight so
    psi(target_goal)=base_goal remains exact, while the field smoothly decays
    before the target and after the base.
    """

    def __init__(
        self,
        base_goal: np.ndarray,
        target_goal: np.ndarray,
        config: FiniteTubeGoalDiffeomorphismConfig | None = None,
    ):
        config = FiniteTubeGoalDiffeomorphismConfig() if config is None else config
        if config.parallel_margin <= 0:
            raise ValueError("parallel_margin must be positive.")
        super().__init__(base_goal=base_goal, target_goal=target_goal, config=config)
        self.parallel_margin = config.parallel_margin

    def vector_field(self, y: np.ndarray) -> np.ndarray:
        if self.centerline_speed == 0.0:
            return np.zeros(self.dim, dtype=np.float64)
        weight, _ = self._finite_weight_and_gradient(np.asarray(y, dtype=np.float64))
        return self.centerline_speed * weight * self.direction

    def vector_field_jacobian(self, y: np.ndarray) -> np.ndarray:
        if self.centerline_speed == 0.0:
            return np.zeros((self.dim, self.dim), dtype=np.float64)
        _, grad_weight = self._finite_weight_and_gradient(np.asarray(y, dtype=np.float64))
        return np.outer(self.centerline_speed * self.direction, grad_weight)

    def _finite_weight_and_gradient(self, y: np.ndarray) -> tuple[float, np.ndarray]:
        perp = self._perpendicular_offset(y)
        perp_weight = float(np.exp(-(perp @ perp) / (self.radius * self.radius)))
        grad_perp_weight = perp_weight * (-2.0 / (self.radius * self.radius)) * perp

        parallel = self._parallel_coordinate(y)
        parallel_weight, d_parallel_weight = self._parallel_weight_and_derivative(parallel)

        weight = perp_weight * parallel_weight
        grad_weight = (
            parallel_weight * grad_perp_weight
            + perp_weight * d_parallel_weight * self.direction
        )
        return weight, grad_weight

    def _parallel_coordinate(self, y: np.ndarray) -> float:
        return float((y - self.target_goal) @ self.direction)

    def _parallel_weight_and_derivative(self, s: float) -> tuple[float, float]:
        margin = self.parallel_margin
        if s < 0.0:
            return self._gaussian_tail(s, margin)
        if s > self.distance:
            distance_from_segment = s - self.distance
            return self._gaussian_tail(distance_from_segment, margin)
        return 1.0, 0.0

    @staticmethod
    def _gaussian_tail(offset: float, margin: float) -> tuple[float, float]:
        weight = float(np.exp(-((offset / margin) ** 2)))
        derivative = weight * (-2.0 * offset / (margin * margin))
        return weight, derivative
