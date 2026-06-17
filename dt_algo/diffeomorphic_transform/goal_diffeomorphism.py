from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FlowGoalDiffeomorphismConfig:
    radius: float = 0.45
    flow_time: float = 1.0
    integration_steps: int = 24
    eps: float = 1e-12


class FlowGoalDiffeomorphism:
    """Goal-relocation diffeomorphism built as a flow of a smooth vector field.

    The diffeomorphism follows the paper's DT construction: choose an
    infinitesimal generator V, then define psi(y) = gamma(T, y), where gamma is
    the flow induced by y_dot = V(y). The inverse is gamma(-T, y).

    V is a Gaussian tube field whose centerline runs from target_goal to
    base_goal. Along that centerline the velocity is constant, so
    psi(target_goal) = base_goal exactly up to numerical precision. Away from
    the tube, the field decays smoothly.
    """

    def __init__(
        self,
        base_goal: np.ndarray,
        target_goal: np.ndarray,
        config: FlowGoalDiffeomorphismConfig | None = None,
    ):
        self.base_goal = np.asarray(base_goal, dtype=np.float64)
        self.target_goal = np.asarray(target_goal, dtype=np.float64)
        if self.base_goal.shape != self.target_goal.shape:
            raise ValueError("base_goal and target_goal must have the same shape.")

        self.config = FlowGoalDiffeomorphismConfig() if config is None else config
        if self.config.radius <= 0:
            raise ValueError("radius must be positive.")
        if self.config.flow_time <= 0:
            raise ValueError("flow_time must be positive.")
        if self.config.integration_steps <= 0:
            raise ValueError("integration_steps must be positive.")

        self.dim = self.base_goal.shape[0]
        self.radius = self.config.radius
        self.flow_time = self.config.flow_time
        self.integration_steps = self.config.integration_steps
        self.displacement = self.base_goal - self.target_goal
        self.distance = float(np.linalg.norm(self.displacement))
        if self.distance <= self.config.eps:
            self.direction = np.zeros_like(self.displacement)
            self.centerline_speed = 0.0
        else:
            self.direction = self.displacement / self.distance
            self.centerline_speed = self.distance / self.flow_time

    def forward(self, y: np.ndarray) -> np.ndarray:
        return self._integrate_state_and_jacobian(y, self.flow_time)[0]

    def forward_and_jacobian(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (psi(y), J_psi(y)) from a single flow integration."""
        return self._integrate_state_and_jacobian(y, self.flow_time)

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return self._integrate_state_and_jacobian(x, -self.flow_time)[0]

    def jacobian(self, y: np.ndarray) -> np.ndarray:
        return self._integrate_state_and_jacobian(y, self.flow_time)[1]

    def det_jacobian(self, y: np.ndarray) -> float:
        return float(np.linalg.det(self.jacobian(y)))

    def vector_field(self, y: np.ndarray) -> np.ndarray:
        if self.centerline_speed == 0.0:
            return np.zeros(self.dim, dtype=np.float64)
        weight = self._tube_weight(np.asarray(y, dtype=np.float64))
        return self.centerline_speed * weight * self.direction

    def vector_field_jacobian(self, y: np.ndarray) -> np.ndarray:
        if self.centerline_speed == 0.0:
            return np.zeros((self.dim, self.dim), dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        weight = self._tube_weight(y)
        perp = self._perpendicular_offset(y)
        grad_weight = weight * (-2.0 / (self.radius * self.radius)) * perp
        return np.outer(self.centerline_speed * self.direction, grad_weight)

    def _integrate_state_and_jacobian(self, point: np.ndarray, duration: float) -> tuple[np.ndarray, np.ndarray]:
        state = np.asarray(point, dtype=np.float64).copy()
        phi = np.eye(self.dim)
        if self.centerline_speed == 0.0 or duration == 0.0:
            return state, phi

        h = duration / self.integration_steps
        for _ in range(self.integration_steps):
            state, phi = self._rk4_step(state, phi, h)
        return state, phi

    def _rk4_step(self, state: np.ndarray, phi: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
        k1_state, k1_phi = self._augmented_dynamics(state, phi)
        k2_state, k2_phi = self._augmented_dynamics(
            state + 0.5 * h * k1_state,
            phi + 0.5 * h * k1_phi,
        )
        k3_state, k3_phi = self._augmented_dynamics(
            state + 0.5 * h * k2_state,
            phi + 0.5 * h * k2_phi,
        )
        k4_state, k4_phi = self._augmented_dynamics(
            state + h * k3_state,
            phi + h * k3_phi,
        )
        next_state = state + (h / 6.0) * (k1_state + 2.0 * k2_state + 2.0 * k3_state + k4_state)
        next_phi = phi + (h / 6.0) * (k1_phi + 2.0 * k2_phi + 2.0 * k3_phi + k4_phi)
        return next_state, next_phi

    def _augmented_dynamics(self, state: np.ndarray, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = self.vector_field(state)
        a = self.vector_field_jacobian(state)
        return v, a @ phi

    def _tube_weight(self, y: np.ndarray) -> float:
        perp = self._perpendicular_offset(y)
        return float(np.exp(-(perp @ perp) / (self.radius * self.radius)))

    def _perpendicular_offset(self, y: np.ndarray) -> np.ndarray:
        offset = y - self.target_goal
        parallel = float(offset @ self.direction)
        return offset - parallel * self.direction


class PullbackGoalDiffeomorphicDS:
    """Pull back a fixed-goal base DS through a goal-relocation flow DT."""

    def __init__(self, base_ds, diffeomorphism: FlowGoalDiffeomorphism):
        self.base_ds = base_ds
        self.diffeomorphism = diffeomorphism

    @property
    def base_goal(self) -> np.ndarray:
        return self.diffeomorphism.base_goal

    @property
    def target_goal(self) -> np.ndarray:
        return self.diffeomorphism.target_goal

    def velocity(self, position: np.ndarray, goal: np.ndarray | None = None) -> np.ndarray:
        position = np.asarray(position, dtype=np.float64)
        x, jac = self.diffeomorphism.forward_and_jacobian(position)
        x_dot = self.base_ds.velocity(x, self.base_goal)
        return np.linalg.solve(jac, x_dot)

    def lyapunov(self, position: np.ndarray) -> float:
        x = self.diffeomorphism.forward(position)
        return self.base_ds.lyapunov(x, self.base_goal)

    def lyapunov_derivative(self, position: np.ndarray) -> float:
        position = np.asarray(position, dtype=np.float64)
        x, jac = self.diffeomorphism.forward_and_jacobian(position)
        velocity = np.linalg.solve(jac, self.base_ds.velocity(x, self.base_goal))
        grad_y = jac.T @ (x - self.base_goal)
        return float(grad_y @ velocity)
