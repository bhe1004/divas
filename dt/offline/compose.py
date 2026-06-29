from __future__ import annotations

import numpy as np

from dt.core.demonstration import Demonstration
from dt.offline.divas import DivasOfflineAugmenter, DivasOfflineConfig
from dt.roles.target import TargetRelocationConfig, TargetRelocationDT


def relocate_goal(
    demo: Demonstration,
    new_goal: np.ndarray,
    warp_radius: float = 0.25,
    parallel_margin: float = 0.15,
    flow_steps: int = 24,
) -> Demonstration:
    """Target DT: warp a demonstration so it ends at ``new_goal``."""

    diffeo = TargetRelocationDT(
        base_goal=demo.q[-1],
        target_goal=np.asarray(new_goal, dtype=np.float64),
        config=TargetRelocationConfig(
            radius=warp_radius,
            parallel_margin=parallel_margin,
            integration_steps=flow_steps,
            finite_tube=True,
        ),
    )
    q = np.empty_like(demo.q)
    qd = np.empty_like(demo.qd)
    for i, state in enumerate(demo.q):
        warped = diffeo.inverse(state)
        q[i] = warped
        jac = diffeo.jacobian(warped)
        qd[i] = np.linalg.solve(jac, demo.qd[i])
    return Demonstration(q=q, qd=qd, u=qd.copy(), g=demo.g.copy(), dt=demo.dt, events=dict(demo.events))


class ComposedOfflineAugmenter:
    """Offline target-relocation optionally followed by DIVAS obstacle avoidance."""

    def __init__(
        self,
        field,
        config: DivasOfflineConfig | None = None,
        goal_warp_radius: float = 0.25,
        use_target: bool = True,
        use_obstacle: bool = True,
    ):
        self.field = field
        self.cfg = config or DivasOfflineConfig()
        self.goal_warp_radius = goal_warp_radius
        self.use_target = use_target
        self.use_obstacle = use_obstacle
        if self.use_obstacle and field is None:
            raise ValueError("field is required when obstacle DT is enabled")
        self.avoider = DivasOfflineAugmenter(field, self.cfg) if self.use_obstacle else None

    def augment(self, demo: Demonstration, points: np.ndarray, new_goals, modes_per_goal: int = 1) -> list[Demonstration]:
        out: list[Demonstration] = []
        goals = list(new_goals) if self.use_target else [demo.goal]
        for goal in goals:
            demo_g = relocate_goal(demo, goal, self.goal_warp_radius) if self.use_target else demo
            if self.use_obstacle:
                result = self.avoider.augment(demo_g, points, n=modes_per_goal)
                out.extend(result.demos)
            else:
                out.append(demo_g)
        return out
