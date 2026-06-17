from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BasicDSConfig:
    lambda_gain: float = 2.0
    max_speed: float = 0.25
    goal_tolerance: float = 0.005
    tracking_tolerance: float = 0.015
    eps: float = 1e-9


class PointAttractorDS:
    """Globally stable point-attractor velocity DS in Cartesian position space."""

    def __init__(self, config: BasicDSConfig):
        self.config = config

    def velocity(self, position: np.ndarray, goal: np.ndarray) -> np.ndarray:
        position = np.asarray(position, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        error = goal - position
        dist = np.linalg.norm(error)
        if dist <= self.config.goal_tolerance:
            return np.zeros(3, dtype=np.float64)
        speed = min(self.config.max_speed, self.config.lambda_gain * dist)
        return speed * error / (dist + self.config.eps)

    def step(self, position: np.ndarray, goal: np.ndarray, dt: float) -> np.ndarray:
        position = np.asarray(position, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)
        velocity = self.velocity(position, goal)
        delta = dt * velocity
        remaining = goal - position
        remaining_norm = np.linalg.norm(remaining)
        if remaining_norm <= self.config.goal_tolerance:
            return goal.copy()
        if np.linalg.norm(delta) >= remaining_norm:
            return goal.copy()
        return position + delta

    def rollout(self, start: np.ndarray, goal: np.ndarray, dt: float, max_steps: int) -> np.ndarray:
        points = [np.asarray(start, dtype=np.float64).copy()]
        x = points[0].copy()
        for _ in range(max_steps):
            x_next = self.step(x, goal, dt)
            points.append(x_next.copy())
            if np.linalg.norm(goal - x_next) <= self.config.goal_tolerance:
                break
            x = x_next
        return np.asarray(points)
