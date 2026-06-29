from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from dt.core.demonstration import Demonstration


@dataclass(frozen=True)
class RoleContext:
    cdf_field: object | None = None
    obstacle_points: np.ndarray | None = None
    obstacle_center: np.ndarray | None = None
    obstacle_radius: float | None = None


class OfflineDT(Protocol):
    name: str

    def apply(self, demo: Demonstration) -> list[Demonstration]:
        ...


class DTRole(Protocol):
    name: str

    def build(
        self,
        demo: Demonstration,
        *,
        target_goal: np.ndarray | None = None,
        context: RoleContext,
    ) -> OfflineDT | None:
        ...
