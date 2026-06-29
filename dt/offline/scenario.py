from __future__ import annotations

from pathlib import Path

import numpy as np

from config_loader import load_configs
from dt.cdf import NeuralCDFField
from dt.core.scenario import OfflineScenarioResult
from dt.core.transform import RoleContext
from dt.offline.compose import OfflineDTComposer
from dt.offline.config import apply_runtime_overrides, load_offline_config
from dt.offline.demo import OfflineDemoBuilder
from dt.offline.goals import WorkspaceTargetBuilder
from dt.offline.obstacles import SphereObstacleBuilder, make_sphere_point_cloud
from dt.offline.replay import ee_trace
from dt.roles.obstacle import ObstacleAvoidanceRole
from dt.roles.target import TargetRelocationRole
from franka_env.control.kinematics import PinocchioKinematics
from franka_env.env.franka_scene import FrankaScene

_DEFAULT_CFG = load_offline_config()
Q_START = _DEFAULT_CFG.demo.q_start
Q_GOAL = _DEFAULT_CFG.demo.q_goal
CKPT = _DEFAULT_CFG.cdf.checkpoint
OBSTACLE_RADIUS = _DEFAULT_CFG.obstacle.radius
OBSTACLE_POINTS = _DEFAULT_CFG.obstacle.n_points


def load_neural_cdf(checkpoint: str | Path | None = None) -> NeuralCDFField:
    ckpt = Path(checkpoint) if checkpoint is not None else CKPT
    if not ckpt.exists():
        raise SystemExit(f"No CDF checkpoint at {ckpt}; train first.")
    return NeuralCDFField(str(ckpt))


def make_default_demo(steps: int | None = None):
    cfg = _DEFAULT_CFG.demo
    if steps is not None:
        cfg = type(cfg)(
            q_start=cfg.q_start,
            q_goal=cfg.q_goal,
            steps=int(steps),
            dt=cfg.dt,
            n_starts=cfg.n_starts,
            start_spread=cfg.start_spread,
            start_seed=cfg.start_seed,
        )
    return OfflineDemoBuilder(cfg).load_or_make()


def make_start_demos(base_demo, n_starts: int, start_spread: float, seed: int = 1):
    cfg = type(_DEFAULT_CFG.demo)(
        q_start=base_demo.start,
        q_goal=base_demo.goal,
        steps=base_demo.horizon,
        dt=base_demo.dt,
        n_starts=n_starts,
        start_spread=start_spread,
        start_seed=seed,
    )
    return OfflineDemoBuilder(cfg).make_starts(base_demo)


def _roles(offline_cfg, use_target: bool, use_obstacle: bool):
    roles = []
    if use_target:
        roles.append(TargetRelocationRole(offline_cfg.target.relocation_config()))
    if use_obstacle:
        roles.append(
            ObstacleAvoidanceRole(
                offline_cfg.obstacle.divas_config(),
                modes=offline_cfg.obstacle.n_augmentations,
            )
        )
    return roles


def build_workspace_first_scenario(
    config_path: str | None = None,
    demo_path: str | Path | None = None,
    checkpoint: str | Path | None = None,
    steps: int | None = None,
    n_goals: int | None = None,
    n_starts: int | None = None,
    spread: float | None = None,
    start_spread: float | None = None,
    use_target: bool | None = None,
    use_obstacle: bool | None = None,
) -> OfflineScenarioResult:
    cfg = load_configs(config_path)
    offline_cfg = apply_runtime_overrides(
        load_offline_config(config_path),
        steps=steps,
        n_goals=n_goals,
        n_starts=n_starts,
        spread=spread,
        start_spread=start_spread,
        checkpoint=checkpoint,
        use_target=use_target,
        use_obstacle=use_obstacle,
    )
    scene = FrankaScene(cfg.environment.robot, obstacles=[])
    kin = PinocchioKinematics(scene, cfg.environment.stabilization, cfg.environment.pinocchio_xml_name)
    kin.ensure()

    demo_builder = OfflineDemoBuilder(offline_cfg.demo)
    demo = demo_builder.load_or_make(demo_path)
    demos = demo_builder.make_starts(demo)
    ee = ee_trace(scene, demo.q)

    goal_rng = np.random.default_rng(offline_cfg.target.goal_seed)
    target_set = WorkspaceTargetBuilder(offline_cfg.target, seed_arm=offline_cfg.demo.q_goal).build(
        demo,
        ee[-1],
        kin,
        scene,
        goal_rng,
    )
    obstacle = SphereObstacleBuilder(offline_cfg.obstacle).build(ee)

    field = load_neural_cdf(offline_cfg.cdf.checkpoint) if offline_cfg.obstacle.enabled else None
    context = RoleContext(
        cdf_field=field,
        obstacle_points=obstacle.points,
        obstacle_center=obstacle.center,
        obstacle_radius=obstacle.radius,
    )
    composed = OfflineDTComposer(_roles(offline_cfg, offline_cfg.target.enabled, offline_cfg.obstacle.enabled)).compose(
        demos,
        target_set.q_goals,
        context,
    )
    traces = [ee_trace(scene, d.q) for d in demos] + [ee_trace(scene, d.q) for d in composed]
    n_goal_candidates = len(target_set.q_goals)
    return OfflineScenarioResult(
        cfg=cfg,
        offline_cfg=offline_cfg,
        scene=scene,
        demo=demo,
        demos=demos,
        composed=composed,
        points=obstacle.points,
        obstacle_center=obstacle.center,
        obstacle_radius=obstacle.radius,
        goal_ee=target_set.ee_goals,
        traces=traces,
        use_target=offline_cfg.target.enabled,
        use_obstacle=offline_cfg.obstacle.enabled,
        n_starts=len(demos),
        n_goals=n_goal_candidates,
        n_candidates=len(demos) * n_goal_candidates,
    )
