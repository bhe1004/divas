from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dt.core.demonstration import Demonstration


@dataclass
class OfflineScenarioResult:
    cfg: object
    offline_cfg: object
    scene: object
    demo: Demonstration
    demos: list[Demonstration]
    composed: list[Demonstration]
    points: np.ndarray
    obstacle_center: np.ndarray
    obstacle_radius: float
    goal_ee: np.ndarray
    traces: list[np.ndarray]
    use_target: bool
    use_obstacle: bool
    n_starts: int
    n_goals: int
    n_candidates: int
