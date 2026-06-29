from __future__ import annotations

import numpy as np


class FlowDiffeomorphism:
    """Diffeomorphism produced by integrating a smooth vector field.

    Subclasses provide ``vector_field`` and ``vector_field_jacobian``. The base
    class integrates both the state and the variational equation with RK4, so
    every role-specific DT shares the same numerical convention.
    """

    def __init__(self, dim: int, flow_time: float = 1.0, integration_steps: int = 24):
        if dim <= 0:
            raise ValueError("dim must be positive.")
        if flow_time <= 0:
            raise ValueError("flow_time must be positive.")
        if integration_steps <= 0:
            raise ValueError("integration_steps must be positive.")
        self.dim = int(dim)
        self.flow_time = float(flow_time)
        self.integration_steps = int(integration_steps)

    def forward(self, y: np.ndarray) -> np.ndarray:
        return self._integrate_state_and_jacobian(y, self.flow_time)[0]

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return self._integrate_state_and_jacobian(x, -self.flow_time)[0]

    def forward_and_jacobian(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._integrate_state_and_jacobian(y, self.flow_time)

    def jacobian(self, y: np.ndarray) -> np.ndarray:
        return self.forward_and_jacobian(y)[1]

    def det_jacobian(self, y: np.ndarray) -> float:
        return float(np.linalg.det(self.jacobian(y)))

    def vector_field(self, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def vector_field_jacobian(self, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _integrate_state_and_jacobian(self, point: np.ndarray, duration: float) -> tuple[np.ndarray, np.ndarray]:
        state = np.asarray(point, dtype=np.float64).copy()
        if state.shape != (self.dim,):
            raise ValueError(f"point must have shape ({self.dim},), got {state.shape}.")
        phi = np.eye(self.dim, dtype=np.float64)
        if duration == 0.0:
            return state, phi

        h = duration / self.integration_steps
        for _ in range(self.integration_steps):
            state, phi = self._rk4_step(state, phi, h)
        return state, phi

    def _rk4_step(self, state: np.ndarray, phi: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
        k1_s, k1_p = self._augmented_dynamics(state, phi)
        k2_s, k2_p = self._augmented_dynamics(state + 0.5 * h * k1_s, phi + 0.5 * h * k1_p)
        k3_s, k3_p = self._augmented_dynamics(state + 0.5 * h * k2_s, phi + 0.5 * h * k2_p)
        k4_s, k4_p = self._augmented_dynamics(state + h * k3_s, phi + h * k3_p)
        next_state = state + (h / 6.0) * (k1_s + 2.0 * k2_s + 2.0 * k3_s + k4_s)
        next_phi = phi + (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        return next_state, next_phi

    def _augmented_dynamics(self, state: np.ndarray, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = np.asarray(self.vector_field(state), dtype=np.float64)
        a = np.asarray(self.vector_field_jacobian(state), dtype=np.float64)
        return v, a @ phi


class IdentityDiffeomorphism:
    def __init__(self, dim: int):
        self.dim = int(dim)

    def forward(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=np.float64).copy()

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64).copy()

    def forward_and_jacobian(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(y, dtype=np.float64)
        return y.copy(), np.eye(self.dim, dtype=np.float64)

    def jacobian(self, y: np.ndarray) -> np.ndarray:
        return np.eye(self.dim, dtype=np.float64)

