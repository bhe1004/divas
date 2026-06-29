"""Compose two diffeomorphisms — goal-relocation (target DT) ∘ obstacle-avoidance
(DIVAS avoidance DT) — to augment a demo with BOTH a changed goal and obstacle
avoidance.

  q_t^k = Φ_avoid( ψ_goal^{-1}(q_t^0) ),   q̇_t^k = J_avoid · J_goal^{-1} · q̇_t^0

Diffeomorphisms form a group, so the composition is itself a diffeomorphism; we
apply it by first goal-relocating the demo, then running the avoidance pass on the
relocated demo (its protected endpoints become {start, NEW goal}).

Goal-relocation uses dt_algo's DiffeomorphicAugmenter; obstacle-avoidance uses the
DIVAS DivasAugmenter. Both reused as-is. The goal-relocation warp_radius is kept
small (<=0.25) so the START is preserved exactly (a large radius drifts the start
and breaks the composition).
"""
from __future__ import annotations

import numpy as np

from dt_algo.augmentation import DiffeomorphicAugmenter

from divas_aug.augment import DivasAugmenter
from divas_aug.config import DivasConfig
from divas_aug.demo import Demonstration


def relocate_goal(demo: Demonstration, new_goal: np.ndarray,
                  warp_radius: float = 0.25, parallel_margin: float = 0.15,
                  flow_steps: int = 24) -> Demonstration:
    """Target DT: warp the demo so it ends at ``new_goal`` (start preserved).

    Uses ψ^{-1} (goal-relocation diffeomorphism); velocities warp by the inverse
    Jacobian. ``base_goal`` is the demo's own endpoint.
    """
    base_goal = demo.q[-1]
    aug = DiffeomorphicAugmenter(
        warp_radius=warp_radius, parallel_margin=parallel_margin,
        flow_steps=flow_steps, diffeomorphism_type="finite_tube",
    )
    w = aug.augment(demo.q, base_goal=base_goal, new_goal=np.asarray(new_goal, float),
                    demo_velocities=demo.qd)
    return Demonstration(q=w.states, qd=w.velocities, u=w.velocities.copy(),
                         g=demo.g.copy(), dt=demo.dt, events=dict(demo.events))


class ComposedAugmenter:
    """Goal-relocation ∘ avoidance: one demo -> demos with varied goals AND avoidance."""

    def __init__(self, field, config: DivasConfig | None = None, goal_warp_radius: float = 0.25):
        self.field = field
        self.cfg = config or DivasConfig()
        self.goal_warp_radius = goal_warp_radius
        self.avoider = DivasAugmenter(field, self.cfg)

    def augment(self, demo: Demonstration, points: np.ndarray, new_goals,
                modes_per_goal: int = 1) -> list[Demonstration]:
        out: list[Demonstration] = []
        for g in new_goals:
            demo_g = relocate_goal(demo, g, self.goal_warp_radius)     # target DT
            res = self.avoider.augment(demo_g, points, n=modes_per_goal)  # avoidance DT
            out.extend(res.demos)
        return out
