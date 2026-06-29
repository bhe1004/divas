from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dt.core.demonstration import Demonstration
from dt.core.transform import DTRole, RoleContext
from dt.offline.divas import DivasOfflineConfig
from dt.roles.obstacle import ObstacleAvoidanceRole
from dt.roles.target import TargetRelocationConfig, TargetRelocationRole, relocate_demo_goal


def relocate_goal(
    demo: Demonstration,
    new_goal: np.ndarray,
    warp_radius: float = 0.25,
    parallel_margin: float = 0.15,
    flow_steps: int = 24,
) -> Demonstration:
    """Compatibility wrapper for the offline target DT."""

    return relocate_demo_goal(
        demo,
        new_goal,
        TargetRelocationConfig(
            radius=warp_radius,
            parallel_margin=parallel_margin,
            integration_steps=flow_steps,
            finite_tube=True,
        ),
    )


@dataclass
class OfflineDTComposer:
    roles: list[DTRole]

    def compose(
        self,
        demos: list[Demonstration],
        goals: list[np.ndarray],
        context: RoleContext,
    ) -> list[Demonstration]:
        out: list[Demonstration] = []
        for demo in demos:
            for goal in goals:
                branches = [demo]
                for role in self.roles:
                    next_branches: list[Demonstration] = []
                    for branch in branches:
                        transform = role.build(branch, target_goal=goal, context=context)
                        if transform is None:
                            next_branches.append(branch)
                        else:
                            next_branches.extend(transform.apply(branch))
                    branches = next_branches
                    if not branches:
                        break
                out.extend(branches)
        return out


class ComposedOfflineAugmenter:
    """Compatibility wrapper around role-based offline composition."""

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

    def _roles(self, modes_per_goal: int) -> list[DTRole]:
        roles: list[DTRole] = []
        if self.use_target:
            roles.append(
                TargetRelocationRole(
                    TargetRelocationConfig(
                        radius=self.goal_warp_radius,
                        parallel_margin=0.15,
                        integration_steps=24,
                        finite_tube=True,
                    )
                )
            )
        if self.use_obstacle:
            roles.append(ObstacleAvoidanceRole(self.cfg, modes=modes_per_goal))
        return roles

    def augment(self, demo: Demonstration, points: np.ndarray, new_goals, modes_per_goal: int = 1) -> list[Demonstration]:
        goals = list(new_goals) if self.use_target else [demo.goal]
        context = RoleContext(cdf_field=self.field, obstacle_points=points)
        return OfflineDTComposer(self._roles(modes_per_goal)).compose([demo], goals, context)
