from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dt.offline.config import OfflineObstacleConfig


@dataclass
class SphereObstacle:
    center: np.ndarray
    radius: float
    points: np.ndarray


def make_sphere_point_cloud(
    center: np.ndarray,
    radius: float,
    n_points: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(0) if rng is None else rng
    directions = rng.standard_normal((int(n_points), 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return np.asarray(center, dtype=np.float64)[None, :] + float(radius) * directions


class SphereObstacleBuilder:
    def __init__(self, config: OfflineObstacleConfig):
        self.config = config

    def build(self, reference_ee_trace: np.ndarray, rng: np.random.Generator | None = None) -> SphereObstacle:
        rng = np.random.default_rng(self.config.point_seed) if rng is None else rng
        center = reference_ee_trace[len(reference_ee_trace) // 2] + self.config.offset
        points = make_sphere_point_cloud(center, self.config.radius, self.config.n_points, rng)
        return SphereObstacle(center=center, radius=self.config.radius, points=points)
