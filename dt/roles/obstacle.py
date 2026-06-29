from __future__ import annotations

from dataclasses import dataclass

from dt.core.demonstration import Demonstration
from dt.core.transform import RoleContext
from dt.offline.divas import DivasOfflineAugmenter, DivasOfflineConfig


@dataclass(frozen=True)
class ObstacleAvoidanceOfflineDT:
    field: object
    points: object
    config: DivasOfflineConfig
    modes: int = 1
    name: str = "obstacle"

    def apply(self, demo: Demonstration) -> list[Demonstration]:
        result = DivasOfflineAugmenter(self.field, self.config).augment(demo, self.points, n=self.modes)
        return result.demos


@dataclass(frozen=True)
class ObstacleAvoidanceRole:
    config: DivasOfflineConfig
    enabled: bool = True
    modes: int = 1
    name: str = "obstacle"

    def build(
        self,
        demo: Demonstration,
        *,
        target_goal=None,
        context: RoleContext,
    ) -> ObstacleAvoidanceOfflineDT | None:
        if not self.enabled:
            return None
        if context.cdf_field is None:
            raise ValueError("cdf_field is required for ObstacleAvoidanceRole")
        if context.obstacle_points is None:
            raise ValueError("obstacle_points is required for ObstacleAvoidanceRole")
        return ObstacleAvoidanceOfflineDT(
            field=context.cdf_field,
            points=context.obstacle_points,
            config=self.config,
            modes=self.modes,
        )
