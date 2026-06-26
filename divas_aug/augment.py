"""DivasAugmenter: one demonstration + scene -> K collision-aware demonstrations.

Orchestrates DIVAS steps 4-13: build the deformation context from the CDF query,
sample route anchors, build δ_t^k, lift to W_k, flow it into Φ_k (reusing the
dt_algo RK4 engine), pushforward state+action, and filter.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from divas_aug.config import DivasConfig
from divas_aug.deformation import build_context, build_deformation, sample_anchor
from divas_aug.demo import Demonstration
from divas_aug.filtering import filter_demo
from divas_aug.generator import DeformationFieldDiffeomorphism, DemoLiftedField


@dataclass
class AugmentationResult:
    demos: list[Demonstration]
    reports: list[dict]      # per-accepted-demo filter report
    n_attempted: int
    n_rejected: int


class DivasAugmenter:
    def __init__(self, field, config: DivasConfig | None = None):
        self.field = field
        self.cfg = config or DivasConfig()

    def _protected_configs(self, demo: Demonstration) -> np.ndarray:
        """Configs the flow must fix exactly: endpoints + event timesteps."""
        idx = [0, demo.horizon - 1] + list(demo.events.values())
        return demo.q[np.unique(idx)]

    def _pushforward(self, demo: Demonstration, diffeo) -> Demonstration:
        """q_t^k = Φ_k(q_t^0),  q̇_t^k = J_{Φ_k}(q_t^0) q̇_t^0,  u = q̇,  g preserved."""
        q_k = np.empty_like(demo.q)
        qd_k = np.empty_like(demo.qd)
        for t in range(demo.horizon):
            x, jac = diffeo.forward_and_jacobian(demo.q[t])
            q_k[t] = x
            qd_k[t] = jac @ demo.qd[t]
        return Demonstration(q=q_k, qd=qd_k, u=qd_k.copy(), g=demo.g.copy(),
                             dt=demo.dt, events=dict(demo.events))

    def augment(self, demo: Demonstration, points: np.ndarray, n: int | None = None) -> AugmentationResult:
        cfg = self.cfg
        n = cfg.n_augmentations if n is None else n
        rng = np.random.default_rng(cfg.seed)
        ctx = build_context(demo, self.field, points, cfg.d_safe, cfg.beta)

        demos: list[Demonstration] = []
        reports: list[dict] = []
        attempted = 0
        rejected = 0
        for _ in range(n):
            attempted += 1
            anchor = sample_anchor(ctx, self.field, points, cfg.rho, rng, cfg.anchor_tries)
            if anchor is None:
                rejected += 1
                continue
            delta = build_deformation(ctx, anchor, cfg.lambda_d, cfg.lambda_a, cfg.delta_max)
            lifted = DemoLiftedField(demo.q, delta, cfg.sigma_gamma,
                                     protected_q=self._protected_configs(demo),
                                     sigma_env=cfg.sigma_env)
            diffeo = DeformationFieldDiffeomorphism(lifted, cfg.flow_time, cfg.flow_steps)
            demo_k = self._pushforward(demo, diffeo)
            ok, report = filter_demo(demo_k, demo, self.field, points, cfg)
            if ok:
                demos.append(demo_k)
                reports.append(report)
            else:
                rejected += 1
        return AugmentationResult(demos=demos, reports=reports,
                                  n_attempted=attempted, n_rejected=rejected)
