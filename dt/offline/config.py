from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from dt.offline.divas import DivasOfflineConfig
from dt.roles.target import TargetRelocationConfig

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OFFLINE_CONFIG = ROOT / "dt" / "offline_config.json"


@dataclass(frozen=True)
class OfflineDemoConfig:
    q_start: np.ndarray
    q_goal: np.ndarray
    steps: int
    dt: float
    n_starts: int
    start_spread: float
    start_seed: int


@dataclass(frozen=True)
class OfflineTargetConfig:
    enabled: bool
    n_goals: int
    offset_min_xyz: np.ndarray
    offset_max_xyz: np.ndarray
    spread_scale: float
    goal_seed: int
    goal_warp_radius: float
    parallel_margin: float
    flow_time: float
    flow_steps: int

    def relocation_config(self) -> TargetRelocationConfig:
        return TargetRelocationConfig(
            radius=self.goal_warp_radius,
            parallel_margin=self.parallel_margin,
            flow_time=self.flow_time,
            integration_steps=self.flow_steps,
            finite_tube=True,
        )


@dataclass(frozen=True)
class OfflineObstacleConfig:
    enabled: bool
    offset: np.ndarray
    radius: float
    n_points: int
    point_seed: int
    seed: int
    d_safe: float
    beta: float
    lambda_d: float
    lambda_a: float
    delta_max: float | None
    sigma_gamma: float
    sigma_env: float
    rho: float
    anchor_tries: int
    flow_time: float
    flow_steps: int
    d_min: float
    smoothness_thresh: float
    event_eps: float
    pushforward_tol: float
    n_augmentations: int

    def divas_config(self) -> DivasOfflineConfig:
        return DivasOfflineConfig(
            n_augmentations=self.n_augmentations,
            seed=self.seed,
            lambda_d=self.lambda_d,
            lambda_a=self.lambda_a,
            delta_max=self.delta_max,
            sigma_gamma=self.sigma_gamma,
            sigma_env=self.sigma_env,
            rho=self.rho,
            beta=self.beta,
            d_safe=self.d_safe,
            anchor_tries=self.anchor_tries,
            flow_time=self.flow_time,
            flow_steps=self.flow_steps,
            d_min=self.d_min,
            smoothness_thresh=self.smoothness_thresh,
            event_eps=self.event_eps,
            pushforward_tol=self.pushforward_tol,
        )


@dataclass(frozen=True)
class OfflineCDFConfig:
    checkpoint: Path


@dataclass(frozen=True)
class OfflineReplayConfig:
    speed: float
    obstacle_alpha: float


@dataclass(frozen=True)
class OfflineConfig:
    demo: OfflineDemoConfig
    target: OfflineTargetConfig
    obstacle: OfflineObstacleConfig
    cdf: OfflineCDFConfig
    replay: OfflineReplayConfig


def _strip_comments(obj):
    if isinstance(obj, dict):
        return {k: _strip_comments(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_comments(v) for v in obj]
    return obj


def _load_json(path: Path) -> dict:
    with open(path, "r") as f:
        return _strip_comments(json.load(f))


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _override_path(config_path: str | Path | None) -> Path | None:
    if config_path is None:
        return None
    path = Path(config_path)
    if path.is_file():
        return path
    path = path / "offline.json"
    return path if path.exists() else None


def _project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _target_offset_range(target: dict) -> tuple[np.ndarray, np.ndarray]:
    if "offset_range_xyz" in target:
        ranges = target["offset_range_xyz"]
        lo = np.asarray([ranges["x"][0], ranges["y"][0], ranges["z"][0]], dtype=np.float64)
        hi = np.asarray([ranges["x"][1], ranges["y"][1], ranges["z"][1]], dtype=np.float64)
    else:
        spread = np.asarray(target["spread_xyz"], dtype=np.float64)
        lo = -spread
        hi = spread
    if np.any(lo > hi):
        raise ValueError("target offset ranges must satisfy min <= max for every axis.")
    return lo, hi


def _build_config(data: dict) -> OfflineConfig:
    demo = data["demo"]
    target = data["target"]
    obstacle = data["obstacle"]
    cdf = data["cdf"]
    replay = data["replay"]
    offset_min_xyz, offset_max_xyz = _target_offset_range(target)
    return OfflineConfig(
        demo=OfflineDemoConfig(
            q_start=np.asarray(demo["q_start"], dtype=np.float64),
            q_goal=np.asarray(demo["q_goal"], dtype=np.float64),
            steps=int(demo["steps"]),
            dt=float(demo["dt"]),
            n_starts=int(demo["n_starts"]),
            start_spread=float(demo["start_spread"]),
            start_seed=int(demo["start_seed"]),
        ),
        target=OfflineTargetConfig(
            enabled=bool(target["enabled"]),
            n_goals=int(target["n_goals"]),
            offset_min_xyz=offset_min_xyz,
            offset_max_xyz=offset_max_xyz,
            spread_scale=float(target["spread_scale"]),
            goal_seed=int(target["goal_seed"]),
            goal_warp_radius=float(target["goal_warp_radius"]),
            parallel_margin=float(target["parallel_margin"]),
            flow_time=float(target["flow_time"]),
            flow_steps=int(target["flow_steps"]),
        ),
        obstacle=OfflineObstacleConfig(
            enabled=bool(obstacle["enabled"]),
            offset=np.asarray(obstacle["offset"], dtype=np.float64),
            radius=float(obstacle["radius"]),
            n_points=int(obstacle["n_points"]),
            point_seed=int(obstacle["point_seed"]),
            seed=int(obstacle["seed"]),
            d_safe=float(obstacle["d_safe"]),
            beta=float(obstacle["beta"]),
            lambda_d=float(obstacle["lambda_d"]),
            lambda_a=float(obstacle["lambda_a"]),
            delta_max=None if obstacle["delta_max"] is None else float(obstacle["delta_max"]),
            sigma_gamma=float(obstacle["sigma_gamma"]),
            sigma_env=float(obstacle["sigma_env"]),
            rho=float(obstacle["rho"]),
            anchor_tries=int(obstacle["anchor_tries"]),
            flow_time=float(obstacle["flow_time"]),
            flow_steps=int(obstacle["flow_steps"]),
            d_min=float(obstacle["d_min"]),
            smoothness_thresh=float(obstacle["smoothness_thresh"]),
            event_eps=float(obstacle["event_eps"]),
            pushforward_tol=float(obstacle["pushforward_tol"]),
            n_augmentations=int(obstacle["n_augmentations"]),
        ),
        cdf=OfflineCDFConfig(checkpoint=_project_path(cdf["checkpoint"])),
        replay=OfflineReplayConfig(
            speed=float(replay["speed"]),
            obstacle_alpha=float(replay["obstacle_alpha"]),
        ),
    )


def load_offline_config(config_path: str | Path | None = None) -> OfflineConfig:
    data = _load_json(DEFAULT_OFFLINE_CONFIG)
    override = _override_path(config_path)
    if override is not None:
        data = _deep_merge(data, _load_json(override))
    return _build_config(data)


def apply_runtime_overrides(
    cfg: OfflineConfig,
    *,
    steps: int | None = None,
    n_goals: int | None = None,
    n_starts: int | None = None,
    spread: float | None = None,
    start_spread: float | None = None,
    checkpoint: str | Path | None = None,
    use_target: bool | None = None,
    use_obstacle: bool | None = None,
) -> OfflineConfig:
    demo = cfg.demo
    target = cfg.target
    obstacle = cfg.obstacle
    cdf = cfg.cdf
    if steps is not None:
        demo = replace(demo, steps=int(steps))
    if n_starts is not None:
        demo = replace(demo, n_starts=int(n_starts))
    if start_spread is not None:
        demo = replace(demo, start_spread=float(start_spread))
    if n_goals is not None:
        target = replace(target, n_goals=int(n_goals))
    if spread is not None:
        target = replace(target, spread_scale=float(spread))
    if use_target is not None:
        target = replace(target, enabled=bool(use_target))
    if use_obstacle is not None:
        obstacle = replace(obstacle, enabled=bool(use_obstacle))
    if checkpoint is not None:
        cdf = replace(cdf, checkpoint=_project_path(checkpoint))
    return replace(cfg, demo=demo, target=target, obstacle=obstacle, cdf=cdf)
