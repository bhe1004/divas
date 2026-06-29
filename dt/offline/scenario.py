from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config_loader import load_configs
from dt.cdf import NeuralCDFField
from dt.core.demonstration import Demonstration, FR3_Q_MAX, FR3_Q_MIN, SplineDemoSource, load_demo
from dt.offline.compose import ComposedOfflineAugmenter
from dt.offline.divas import DivasOfflineConfig
from dt.offline.replay import ee_trace
from franka_env.control.kinematics import PinocchioKinematics
from franka_env.env.franka_scene import FrankaScene

ROOT = Path(__file__).resolve().parents[2]
Q_START = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
Q_GOAL = np.array([-0.147, -1.256, -0.777, -2.321, 0.047, 1.383, 0.541])
CKPT = ROOT / "outputs/cdf/cdf_net.pt"
OBSTACLE_RADIUS = 0.05
OBSTACLE_POINTS = 128


@dataclass
class OfflineScenarioResult:
    cfg: object
    scene: FrankaScene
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


def load_neural_cdf(checkpoint: str | Path | None = None) -> NeuralCDFField:
    ckpt = Path(checkpoint) if checkpoint is not None else CKPT
    if not ckpt.exists():
        raise SystemExit(f"No CDF checkpoint at {ckpt}; train first.")
    return NeuralCDFField(str(ckpt))


def ik_arm(kin: PinocchioKinematics, scene: FrankaScene, ee_pos, seed_arm) -> np.ndarray:
    q_seed = scene.data.qpos.copy()
    q_seed[scene.ids.arm_qpos_idx] = seed_arm
    full = kin.solve_ik(q_seed, np.asarray(ee_pos, dtype=np.float64))
    return full[scene.ids.arm_qpos_idx].copy()


def make_default_demo(steps: int) -> Demonstration:
    return SplineDemoSource(Q_START, Q_GOAL, n_steps=steps, dt=0.02).sample()


def make_start_demos(base_demo: Demonstration, n_starts: int, start_spread: float, seed: int = 1) -> list[Demonstration]:
    n_starts = max(1, int(n_starts))
    demos = [base_demo]
    if n_starts == 1:
        return demos

    rng = np.random.default_rng(seed)
    q_min = FR3_Q_MIN if base_demo.dim == FR3_Q_MIN.shape[0] else np.full(base_demo.dim, -np.inf)
    q_max = FR3_Q_MAX if base_demo.dim == FR3_Q_MAX.shape[0] else np.full(base_demo.dim, np.inf)
    spread = max(0.0, float(start_spread))
    for _ in range(n_starts - 1):
        q_start = np.clip(base_demo.start + spread * rng.uniform(-1.0, 1.0, base_demo.dim), q_min, q_max)
        demos.append(SplineDemoSource(q_start, base_demo.goal, n_steps=base_demo.horizon, dt=base_demo.dt).sample())
    return demos


def make_sphere_point_cloud(
    center: np.ndarray,
    radius: float = OBSTACLE_RADIUS,
    n_points: int = OBSTACLE_POINTS,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(0) if rng is None else rng
    directions = rng.standard_normal((int(n_points), 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return np.asarray(center, dtype=np.float64)[None, :] + float(radius) * directions


def build_workspace_first_scenario(
    config_path: str | None = None,
    demo_path: str | Path | None = None,
    checkpoint: str | Path | None = None,
    steps: int = 300,
    n_goals: int = 10,
    n_starts: int = 1,
    spread: float = 1.0,
    start_spread: float = 0.15,
    use_target: bool = True,
    use_obstacle: bool = True,
) -> OfflineScenarioResult:
    cfg = load_configs(config_path)
    scene = FrankaScene(cfg.environment.robot, obstacles=[])
    kin = PinocchioKinematics(scene, cfg.environment.stabilization, cfg.environment.pinocchio_xml_name)
    kin.ensure()

    demo = load_demo(demo_path) if demo_path is not None else make_default_demo(steps)
    demos = make_start_demos(demo, n_starts, start_spread)
    ee = ee_trace(scene, demo.q)
    ee_goal = ee[-1]
    obstacle_center = ee[len(ee) // 2] + np.array([0.0, -0.04, 0.0])

    rng = np.random.default_rng(0)
    new_q_goals = []
    goal_ee = []
    if use_target:
        for _ in range(n_goals):
            offset = spread * rng.uniform(-1, 1, 3) * np.array([0.12, 0.12, 0.10])
            g_ee = ee_goal + offset
            new_q_goals.append(ik_arm(kin, scene, g_ee, seed_arm=Q_GOAL))
            goal_ee.append(g_ee)
    else:
        new_q_goals.append(demo.goal)
        goal_ee.append(ee_goal)

    points = make_sphere_point_cloud(obstacle_center, OBSTACLE_RADIUS, OBSTACLE_POINTS, rng)

    field = load_neural_cdf(checkpoint) if use_obstacle else None
    aug_cfg = dataclasses.replace(
        DivasOfflineConfig(),
        d_safe=0.7,
        lambda_d=0.38,
        lambda_a=0.1,
        delta_max=0.45,
        n_augmentations=1,
    )
    augmenter = ComposedOfflineAugmenter(
        field,
        aug_cfg,
        goal_warp_radius=0.25,
        use_target=use_target,
        use_obstacle=use_obstacle,
    )
    composed = []
    for start_demo in demos:
        composed.extend(
            augmenter.augment(
                start_demo,
                points,
                new_goals=new_q_goals,
                modes_per_goal=1,
            )
        )
    traces = [ee_trace(scene, d.q) for d in demos] + [ee_trace(scene, d.q) for d in composed]
    n_goal_candidates = len(new_q_goals) if use_target else 1
    return OfflineScenarioResult(
        cfg=cfg,
        scene=scene,
        demo=demo,
        demos=demos,
        composed=composed,
        points=points,
        obstacle_center=obstacle_center,
        obstacle_radius=OBSTACLE_RADIUS,
        goal_ee=np.asarray(goal_ee),
        traces=traces,
        use_target=use_target,
        use_obstacle=use_obstacle,
        n_starts=len(demos),
        n_goals=n_goal_candidates,
        n_candidates=len(demos) * n_goal_candidates,
    )
