from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinearDSConfig:
    """Configuration for the pure linear point-attractor DS."""

    lambda_gain: float = 2.0
    eps: float = 1e-12


class LinearPointAttractorDS:
    """Pure linear point attractor: xdot = lambda_gain * (goal - x)."""

    def __init__(self, config: LinearDSConfig):
        if config.lambda_gain <= 0:
            raise ValueError("lambda_gain must be positive.")
        self.config = config

    def velocity(self, position: np.ndarray, goal: np.ndarray) -> np.ndarray:
        position = np.asarray(position, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        return self.config.lambda_gain * (goal - position)

    def jacobian(self, dim: int = 3) -> np.ndarray:
        if dim <= 0:
            raise ValueError("dim must be positive.")
        return -self.config.lambda_gain * np.eye(dim)

    def flow(self, x0: np.ndarray, goal: np.ndarray, t: float) -> np.ndarray:
        x0 = np.asarray(x0, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        return goal + np.exp(-self.config.lambda_gain * t) * (x0 - goal)

    def inverse_flow(self, xt: np.ndarray, goal: np.ndarray, t: float) -> np.ndarray:
        xt = np.asarray(xt, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        return goal + np.exp(self.config.lambda_gain * t) * (xt - goal)

    def lyapunov(self, position: np.ndarray, goal: np.ndarray) -> float:
        error = np.asarray(position, dtype=np.float64) - np.asarray(goal, dtype=np.float64)
        return 0.5 * float(error @ error)

    def lyapunov_derivative(self, position: np.ndarray, goal: np.ndarray) -> float:
        position = np.asarray(position, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        error = position - goal
        return float(error @ self.velocity(position, goal))


class AffineDiffeomorphism:
    """Analytic affine diffeomorphism z = A x + b."""

    def __init__(self, A: np.ndarray, b: np.ndarray):
        A = np.asarray(A, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("A must be a square matrix.")
        if b.shape != (A.shape[0],):
            raise ValueError(f"b must have shape ({A.shape[0]},).")
        try:
            A_inv = np.linalg.inv(A)
        except np.linalg.LinAlgError as exc:
            raise ValueError("A must be invertible.") from exc

        self.A = A
        self.b = b
        self.A_inv = A_inv

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return self.A @ x + self.b

    def inverse(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        return self.A_inv @ (z - self.b)

    def jacobian(self, x: np.ndarray | None = None) -> np.ndarray:
        return self.A.copy()

    def inverse_jacobian(self, x: np.ndarray | None = None) -> np.ndarray:
        return self.A_inv.copy()

    def metric(self) -> np.ndarray:
        return self.A.T @ self.A


class DiffeomorphicTransformedDS:
    """Pull back a linear DS through an analytic diffeomorphism."""

    def __init__(self, base_ds: LinearPointAttractorDS, diffeo: AffineDiffeomorphism):
        self.base_ds = base_ds
        self.diffeo = diffeo

    def velocity(self, position: np.ndarray, goal: np.ndarray) -> np.ndarray:
        position = np.asarray(position, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        z = self.diffeo.forward(position)
        z_goal = self.diffeo.forward(goal)
        z_dot = self.base_ds.velocity(z, z_goal)
        return self.diffeo.inverse_jacobian(position) @ z_dot

    def flow(self, x0: np.ndarray, goal: np.ndarray, t: float) -> np.ndarray:
        z0 = self.diffeo.forward(x0)
        z_goal = self.diffeo.forward(goal)
        z_t = self.base_ds.flow(z0, z_goal, t)
        return self.diffeo.inverse(z_t)

    def inverse_flow(self, xt: np.ndarray, goal: np.ndarray, t: float) -> np.ndarray:
        zt = self.diffeo.forward(xt)
        z_goal = self.diffeo.forward(goal)
        z0 = self.base_ds.inverse_flow(zt, z_goal, t)
        return self.diffeo.inverse(z0)

    def lyapunov(self, position: np.ndarray, goal: np.ndarray) -> float:
        z_error = self.diffeo.forward(position) - self.diffeo.forward(goal)
        return 0.5 * float(z_error @ z_error)

    def lyapunov_derivative(self, position: np.ndarray, goal: np.ndarray) -> float:
        position = np.asarray(position, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        z_error = self.diffeo.forward(position) - self.diffeo.forward(goal)
        grad_pushforward = self.diffeo.jacobian(position) @ self.velocity(position, goal)
        return float(z_error @ grad_pushforward)
