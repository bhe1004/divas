"""Typed DIVAS config loaded from ``divas_aug/config.json`` (own loader so the
existing ``config_loader.py`` stays untouched)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from divas_aug.demo import FR3_Q_MAX, FR3_Q_MIN

ROOT = Path(__file__).resolve().parent


@dataclass
class DivasConfig:
    # augmentation
    n_augmentations: int = 16
    seed: int = 0
    # deformation strengths (gentle => Φ stays a near-rigid warp)
    lambda_d: float = 0.15         # safety (CDF-gradient) strength
    lambda_a: float = 0.1          # route-diversity (anchor) strength
    delta_max: float = 0.25        # cap on ||δ_t|| (rad); None disables
    sigma_gamma: float = 0.3       # lift falloff (rad)
    sigma_env: float = 0.3         # protected-endpoint envelope width (rad)
    rho: float = 0.4               # anchor offset (rad)
    beta: float = 0.2              # proximity-activation softness
    d_safe: float = 0.5            # "near obstacle" threshold (rad)
    anchor_tries: int = 20
    # flow engine (reused dt_algo RK4)
    flow_time: float = 1.0
    flow_steps: int = 24
    # filtering
    d_min: float = 0.1             # min allowed clearance (rad)
    smoothness_thresh: float = 50.0
    event_eps: float = 0.05
    pushforward_tol: float = 1e-2
    # joint limits (default FR3; can be sourced from franka_env later)
    q_min: np.ndarray = field(default_factory=lambda: FR3_Q_MIN.copy())
    q_max: np.ndarray = field(default_factory=lambda: FR3_Q_MAX.copy())

    @staticmethod
    def load(path: str | Path | None = None) -> "DivasConfig":
        cfg_path = Path(path) if path is not None else ROOT / "config.json"
        with open(cfg_path) as f:
            raw = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
        if "q_min" in raw:
            raw["q_min"] = np.asarray(raw["q_min"], dtype=np.float64)
        if "q_max" in raw:
            raw["q_max"] = np.asarray(raw["q_max"], dtype=np.float64)
        return DivasConfig(**raw)
