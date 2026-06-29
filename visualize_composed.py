"""Workspace-first DIVAS scenario + composed (goal-change ∘ avoidance) viewer.

Resolves the "goal is joint-space but obstacle is workspace" difficulty: design
the scene in WORKSPACE (EE start / several EE goals / obstacle), use pinocchio IK
to turn EE goals into joint goals for the target DT, place the obstacle as a
workspace point cloud for the CDF, then run ComposedAugmenter (target ∘ avoidance).

The viewer replays the original demo and each composed demo (reaching a DIFFERENT
goal while avoiding the obstacle), all EE traces overlaid, obstacle in red, goal
points in magenta.

    PYTHONPATH= python visualize_composed.py
    PYTHONPATH= python visualize_composed.py --dry-run
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config_loader import load_configs
from franka_env.control.kinematics import PinocchioKinematics
from franka_env.env.franka_scene import FrankaScene
from franka_env.env.markers import add_sphere_marker, draw_polyline
from franka_env.env.mujoco_viewer import ViewerOverlay, launch_passive
from divas_aug import DivasConfig, SplineDemoSource
from divas_aug.compose import ComposedAugmenter
from visualize_divas import aug_colors, ee_trace

Q_START = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
Q_GOAL = np.array([-0.147, -1.256, -0.777, -2.321, 0.047, 1.383, 0.541])
CKPT = ROOT / "outputs/cdf/cdf_net.pt"


def ik_arm(kin: PinocchioKinematics, scene: FrankaScene, ee_pos, seed_arm) -> np.ndarray:
    """EE world position -> arm joint config via damped-LS IK."""
    q_seed = scene.data.qpos.copy()
    q_seed[scene.ids.arm_qpos_idx] = seed_arm
    full = kin.solve_ik(q_seed, np.asarray(ee_pos, dtype=np.float64))
    return full[scene.ids.arm_qpos_idx].copy()


def build(cdf: str, steps: int, n_goals: int, spread: float):
    cfg = load_configs(None)
    scene = FrankaScene(cfg.environment.robot, obstacles=[])
    kin = PinocchioKinematics(scene, cfg.environment.stabilization, cfg.environment.pinocchio_xml_name)
    kin.ensure()

    demo = SplineDemoSource(Q_START, Q_GOAL, n_steps=steps, dt=0.02).sample()
    ee = ee_trace(scene, demo.q)                    # workspace EE path
    ee_start, ee_goal = ee[0], ee[-1]
    obstacle_center = ee[len(ee) // 2] + np.array([0.0, 0.08, 0.0])

    # design several NEW EE goals near the base goal, then IK -> joint goals
    rng = np.random.default_rng(0)
    new_q_goals, goal_ee = [], []
    for _ in range(n_goals):
        off = spread * rng.uniform(-1, 1, 3) * np.array([0.12, 0.12, 0.10])
        g_ee = ee_goal + off
        new_q_goals.append(ik_arm(kin, scene, g_ee, seed_arm=Q_GOAL))
        goal_ee.append(g_ee)

    # obstacle as a workspace point cloud for the CDF
    v = rng.standard_normal((48, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    points = obstacle_center[None, :] + 0.05 * v * rng.uniform(0.4, 1.0, (48, 1))

    if cdf == "stub":
        from cdf_field import AnalyticStubField
        oc = demo.q[demo.horizon // 2] + 0.3 * np.array([1, -1, 1, 0, -1, 0, 1]) / np.sqrt(5)
        field = AnalyticStubField(obstacle_configs=oc[None, :])
    else:
        from cdf_field import NeuralCDFField
        if not CKPT.exists():
            raise SystemExit(f"No CDF checkpoint at {CKPT}; train first or use --cdf stub.")
        field = NeuralCDFField(CKPT)

    aug_cfg = dataclasses.replace(DivasConfig(), d_safe=0.8, lambda_d=0.2, lambda_a=0.1,
                                  delta_max=0.3, n_augmentations=1)
    composed = ComposedAugmenter(field, aug_cfg, goal_warp_radius=0.25).augment(
        demo, points, new_goals=new_q_goals, modes_per_goal=1)
    print(f"  composed {len(composed)}/{len(new_q_goals)} demos (goal-change ∘ avoidance)")
    return cfg, scene, demo, composed, points, np.asarray(goal_ee)


def draw_overlay(viewer, traces, colors, obstacle_pts, goal_ee, highlight, current_pos):
    s = viewer.user_scn
    s.ngeom = 0
    for p in obstacle_pts:
        add_sphere_marker(s, p, 0.012, [1.0, 0.2, 0.2, 0.9])
    for g in goal_ee:
        add_sphere_marker(s, g, 0.02, [0.9, 0.2, 0.9, 0.9])      # goal points (magenta)
    for i, (tr, col) in enumerate(zip(traces, colors)):
        if i == highlight:
            continue
        draw_polyline(s, tr, line_rgba=col, point_rgba=col, point_size=0.0,
                      line_width=0.004, point_stride=0, max_points=30)
    if 0 <= highlight < len(traces):
        draw_polyline(s, traces[highlight], line_rgba=[1.0, 0.85, 0.1, 0.95],
                      point_rgba=[1.0, 0.85, 0.1, 0.95], point_size=0.0,
                      line_width=0.008, point_stride=0, max_points=60)
    if current_pos is not None:
        add_sphere_marker(s, current_pos, 0.018, [1.0, 0.05, 0.05, 1.0])


def parse_args():
    p = argparse.ArgumentParser(description="Workspace-first composed DIVAS viewer.")
    p.add_argument("--cdf", choices=["neural", "stub"], default="neural")
    p.add_argument("--goals", type=int, default=10, help="number of new goals")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--speed", type=float, default=2.0)
    p.add_argument("--spread", type=float, default=1.0, help="goal spread (workspace)")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    cfg, scene, demo, composed, points, goal_ee = build(args.cdf, args.steps, args.goals, args.spread)

    trajectories = [("original", demo.q)] + [(f"goal {i+1}", d.q) for i, d in enumerate(composed)]
    traces = [ee_trace(scene, q) for _, q in trajectories]
    colors = [[0.1, 0.9, 0.25, 0.9]] + aug_colors(len(composed))

    print(f"composed DIVAS: 1 original + {len(composed)} goal-changed+avoiding demos, "
          f"{len(points)} obstacle pts, {len(goal_ee)} goals (CDF: {args.cdf})")
    if args.dry_run:
        ends = np.array([t[-1] for t in traces[1:]])
        print("dry-run: composed EE endpoints span "
              f"{np.ptp(ends, axis=0).round(3)} m (goal diversity); no viewer")
        return

    scene.reset(demo.q[0])
    with launch_passive(scene) as viewer:
        ViewerOverlay(scene, cfg.environment.viewer).configure_camera(viewer)
        dt = demo.dt / max(args.speed, 1e-3)
        while viewer.is_running():
            for idx, (label, q_traj) in enumerate(trajectories):
                if not viewer.is_running():
                    break
                print(f"  playing {label}")
                for q in q_traj:
                    if not viewer.is_running():
                        break
                    scene.set_arm_qpos(q); scene.forward()
                    draw_overlay(viewer, traces, colors, points, goal_ee, idx, scene.ee_position())
                    viewer.sync()
                    time.sleep(dt)
                time.sleep(0.3)


if __name__ == "__main__":
    main()
