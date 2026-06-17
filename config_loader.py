"""Load the four JSON configs into typed dataclasses.

Layout (defaults live next to each part):
- ``config.json``                      -> ExperimentConfig
- ``dt_algo/config.json``              -> AlgorithmConfig
- ``franka_env/config.json``           -> EnvironmentConfig (+ obstacles)
- ``franka_env/observation/config.json`` -> ObservationConfig

``load_configs(config_dir)`` optionally deep-merges override files found in
``config_dir`` (``experiment.json`` / ``algorithm.json`` / ``environment.json`` /
``observation.json``) on top of the defaults, so experiments can be swapped with
``python main.py --config <dir>``.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from franka_env.config import (
    ControlConfig,
    RobotConfig,
    StabilizationConfig,
    ViewerConfig,
)

ROOT = Path(__file__).resolve().parent

DEFAULT_PATHS = {
    "experiment": ROOT / "config.json",
    "algorithm": ROOT / "dt_algo" / "config.json",
    "environment": ROOT / "franka_env" / "config.json",
    "observation": ROOT / "franka_env" / "observation" / "config.json",
}


# --------------------------------------------------------------------------- #
# Typed config dataclasses
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ObstacleSpec:
    name: str
    type: str
    pos: np.ndarray
    size: float
    rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class AlgorithmConfig:
    mode: str
    lambda_gain: float
    eps: float
    # task-space
    max_speed: float
    base_goal: np.ndarray
    target_goal: np.ndarray
    task_use_diffeomorphism: bool
    task_diffeomorphism_type: str
    task_warp_radius: float
    task_parallel_margin: float
    task_flow_time: float
    task_flow_steps: int
    task_tolerance: float
    # joint-space
    max_joint_speed: float
    base_q: np.ndarray
    target_q: np.ndarray
    joint_use_diffeomorphism: bool
    joint_diffeomorphism_type: str
    joint_warp_radius: float
    joint_parallel_margin: float
    joint_flow_time: float
    joint_flow_steps: int
    joint_tolerance: float


@dataclass(frozen=True)
class ObservationConfig:
    time: bool = True
    joint_position: bool = True
    joint_velocity: bool = True
    ee_pose: bool = True
    ee_velocity: bool = True
    target: bool = True
    obstacles: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int
    n_trials: int
    max_duration: float
    speed: float
    start_ee_base: np.ndarray
    start_jitter_xyz: np.ndarray
    plot_enabled: bool
    plot_output_dir: Path
    plot_grid_shape: tuple[int, int, int]
    plot_margin: float
    record_enabled: bool
    record_output_dir: Path
    record_format: str


@dataclass(frozen=True)
class EnvironmentConfig:
    robot: RobotConfig
    control: ControlConfig
    stabilization: StabilizationConfig
    viewer: ViewerConfig
    pinocchio_xml_name: str
    obstacles: list[ObstacleSpec] = field(default_factory=list)


@dataclass(frozen=True)
class ConfigBundle:
    experiment: ExperimentConfig
    algorithm: AlgorithmConfig
    environment: EnvironmentConfig
    observation: ObservationConfig


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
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


def _read(section: str, config_dir: Path | None) -> dict:
    data = _load_json(DEFAULT_PATHS[section])
    if config_dir is not None:
        override_path = Path(config_dir) / f"{section}.json"
        if override_path.exists():
            data = _deep_merge(data, _load_json(override_path))
    return data


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def _build_experiment(d: dict) -> ExperimentConfig:
    start = d["start"]
    plot = d["plot"]
    record = d["record"]
    return ExperimentConfig(
        seed=int(d["seed"]),
        n_trials=int(d["n_trials"]),
        max_duration=float(d["max_duration"]),
        speed=float(d["speed"]),
        start_ee_base=np.asarray(start["ee_base"], dtype=np.float64),
        start_jitter_xyz=np.asarray(start["jitter_xyz"], dtype=np.float64),
        plot_enabled=bool(plot["enabled"]),
        plot_output_dir=(ROOT / plot["output_dir"]),
        plot_grid_shape=tuple(int(x) for x in plot["grid_shape"]),
        plot_margin=float(plot["margin"]),
        record_enabled=bool(record["enabled"]),
        record_output_dir=(ROOT / record["output_dir"]),
        record_format=str(record["format"]),
    )


def _build_algorithm(d: dict) -> AlgorithmConfig:
    task = d["task"]
    joint = d["joint"]
    return AlgorithmConfig(
        mode=str(d["mode"]),
        lambda_gain=float(d["lambda_gain"]),
        eps=float(d["eps"]),
        max_speed=float(task["max_speed"]),
        base_goal=np.asarray(task["base_goal"], dtype=np.float64),
        target_goal=np.asarray(task["target_goal"], dtype=np.float64),
        task_use_diffeomorphism=bool(task["use_diffeomorphism"]),
        task_diffeomorphism_type=str(task.get("diffeomorphism_type", "flow_tube")),
        task_warp_radius=float(task["warp_radius"]),
        task_parallel_margin=float(task.get("parallel_margin", task["warp_radius"])),
        task_flow_time=float(task["flow_time"]),
        task_flow_steps=int(task["flow_steps"]),
        task_tolerance=float(task["convergence_tolerance"]),
        max_joint_speed=float(joint["max_joint_speed"]),
        base_q=np.asarray(joint["base_q"], dtype=np.float64),
        target_q=np.asarray(joint["target_q"], dtype=np.float64),
        joint_use_diffeomorphism=bool(joint["use_diffeomorphism"]),
        joint_diffeomorphism_type=str(joint.get("diffeomorphism_type", "flow_tube")),
        joint_warp_radius=float(joint["warp_radius"]),
        joint_parallel_margin=float(joint.get("parallel_margin", joint["warp_radius"])),
        joint_flow_time=float(joint["flow_time"]),
        joint_flow_steps=int(joint["flow_steps"]),
        joint_tolerance=float(joint["convergence_tolerance"]),
    )


def _build_obstacles(items: list) -> list[ObstacleSpec]:
    obstacles = []
    for item in items:
        if not isinstance(item, dict) or "pos" not in item:
            continue
        if not item.get("enabled", True):
            continue
        obstacles.append(
            ObstacleSpec(
                name=str(item.get("name", f"obstacle_{len(obstacles)}")),
                type=str(item.get("type", "sphere")),
                pos=np.asarray(item["pos"], dtype=np.float64),
                size=float(item.get("size", 0.05)),
                rgba=tuple(item.get("rgba", [0.9, 0.3, 0.2, 0.6])),
            )
        )
    return obstacles


def _build_environment(d: dict) -> EnvironmentConfig:
    r = d["robot"]
    c = d["control"]
    s = d["stabilization"]
    v = d["viewer"]
    robot = RobotConfig(
        xml_path=(ROOT / r["xml_path"]),
        arm_joint_names=tuple(r["arm_joint_names"]),
        ee_body_name=r["ee_body_name"],
        target_body_name=r["target_body_name"],
        q_init=np.asarray(r["q_init"], dtype=np.float64),
        disable_gravity=bool(r["disable_gravity"]),
    )
    control = ControlConfig(
        kp=np.asarray(c["kp"], dtype=np.float64),
        kd=np.asarray(c["kd"], dtype=np.float64),
        tau_max=np.asarray(c["tau_max"], dtype=np.float64),
        substeps=int(c["substeps"]),
        hold_seconds=float(c["hold_seconds"]),
    )
    stabilization = StabilizationConfig(
        hold_seconds=float(s["hold_seconds"]),
        control_rate=float(s["control_rate"]),
        ik_max_iters=int(s["ik_max_iters"]),
        ik_tol=float(s["ik_tol"]),
        ik_step=float(s["ik_step"]),
        ik_damping=float(s["ik_damping"]),
        ik_orientation_weight=float(s["ik_orientation_weight"]),
        ik_orientation_tol=float(s["ik_orientation_tol"]),
        ik_posture_gain=float(s["ik_posture_gain"]),
    )
    viewer = ViewerConfig(
        speed=float(v["speed"]),
        path_marker_size=float(v["path_marker_size"]),
        trace_marker_size=float(v["trace_marker_size"]),
        path_line_width=float(v["path_line_width"]),
        trace_line_width=float(v["trace_line_width"]),
        trace_point_stride=int(v["trace_point_stride"]),
        trace_max_points=int(v["trace_max_points"]),
        camera_azimuth=float(v["camera_azimuth"]),
        camera_elevation=float(v["camera_elevation"]),
        camera_distance=float(v["camera_distance"]),
        camera_lookat=tuple(float(x) for x in v["camera_lookat"]),
        ghost_start_rgba=tuple(float(x) for x in v["ghost_start_rgba"]),
        ghost_goal_rgba=tuple(float(x) for x in v["ghost_goal_rgba"]),
    )
    return EnvironmentConfig(
        robot=robot,
        control=control,
        stabilization=stabilization,
        viewer=viewer,
        pinocchio_xml_name=str(r.get("pinocchio_xml_name", "fr3.xml")),
        obstacles=_build_obstacles(d.get("obstacles", [])),
    )


def _build_observation(d: dict) -> ObservationConfig:
    inc = d.get("include", {})
    return ObservationConfig(**{k: bool(v) for k, v in inc.items()})


def load_configs(config_dir: str | Path | None = None) -> ConfigBundle:
    return ConfigBundle(
        experiment=_build_experiment(_read("experiment", config_dir)),
        algorithm=_build_algorithm(_read("algorithm", config_dir)),
        environment=_build_environment(_read("environment", config_dir)),
        observation=_build_observation(_read("observation", config_dir)),
    )
