"""Visualize DIVAS in the MuJoCo viewer: the original demonstration and the
augmented ones, with the obstacle point cloud.

Reuses franka_env's scene + viewer (no existing code modified). The robot replays
each trajectory kinematically (set joint angles -> forward kinematics) while every
end-effector trace stays drawn: original in bold green, augmentations in cyan,
obstacle points in red. The currently-playing path is highlighted yellow.

    PYTHONPATH= python visualize_divas.py                 # neural CDF
    PYTHONPATH= python visualize_divas.py --cdf stub
    PYTHONPATH= python visualize_divas.py --dry-run       # build only, no viewer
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
from franka_env.env.franka_scene import FrankaScene
from franka_env.env.markers import add_sphere_marker, draw_polyline
from franka_env.env.mujoco_viewer import ViewerOverlay, launch_passive
from divas_aug import DivasAugmenter, DivasConfig, SplineDemoSource

Q_START = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
Q_GOAL = np.array([-0.147, -1.256, -0.777, -2.321, 0.047, 1.383, 0.541])
CKPT = ROOT / "outputs/cdf/cdf_net.pt"


def ee_trace(scene: FrankaScene, q_traj: np.ndarray) -> np.ndarray:
    """End-effector world path for a joint trajectory (kinematic)."""
    out = []
    for q in q_traj:
        scene.set_arm_qpos(q)
        scene.forward()
        out.append(scene.ee_position().copy())
    return np.asarray(out)


def aug_colors(k: int) -> list[list[float]]:
    """Distinct cyan->blue tints for augmented traces."""
    return [[0.1, 0.5 + 0.5 * i / max(k - 1, 1), 1.0, 0.5] for i in range(k)]


def draw_overlay(viewer, traces, colors, obstacle_pts, highlight: int, current_pos):
    s = viewer.user_scn
    s.ngeom = 0
    # obstacle point cloud (red)
    for p in obstacle_pts:
        add_sphere_marker(s, p, 0.012, [1.0, 0.2, 0.2, 0.9])
    # all EE traces (downsampled lines); highlight the active one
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


def build(cdf: str, steps: int, n: int, spread: float):
    cfg = load_configs(None)
    demo = SplineDemoSource(Q_START, Q_GOAL, n_steps=steps, dt=0.02).sample()

    # obstacle near the EE-path midpoint (FK via a scratch scene)
    scene = FrankaScene(cfg.environment.robot, obstacles=[])
    ee = ee_trace(scene, demo.q)
    center = ee[len(ee) // 2] + np.array([0.0, 0.08, 0.0])
    rng = np.random.default_rng(0)
    v = rng.standard_normal((64, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    points = center[None, :] + 0.05 * v * rng.uniform(0.4, 1.0, (64, 1))

    if cdf == "stub":
        from cdf_field import AnalyticStubField
        oc = demo.q[demo.horizon // 2] + 0.3 * np.array([1, -1, 1, 0, -1, 0, 1]) / np.sqrt(5)
        field = AnalyticStubField(obstacle_configs=oc[None, :])
    else:
        from cdf_field import NeuralCDFField
        if not CKPT.exists():
            raise SystemExit(f"No CDF checkpoint at {CKPT}; train first or use --cdf stub.")
        field = NeuralCDFField(CKPT)

    # stronger deformation for a visible fan-out in the viewer (scaled by --spread)
    vis_cfg = dataclasses.replace(
        DivasConfig(),
        lambda_d=0.15 + 0.25 * spread,
        lambda_a=0.10 + 0.40 * spread,
        delta_max=0.25 + 0.45 * spread,
        d_safe=0.8,
        n_augmentations=n,
    )
    result = DivasAugmenter(field, vis_cfg).augment(demo, points, n=n)
    print(f"  accepted {len(result.demos)}/{result.n_attempted} augmentations")
    return cfg, scene, demo, result.demos, points


def parse_args():
    p = argparse.ArgumentParser(description="Visualize DIVAS in the MuJoCo viewer.")
    p.add_argument("--cdf", choices=["neural", "stub"], default="neural")
    p.add_argument("--n", type=int, default=12, help="number of augmentations to show")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--speed", type=float, default=2.0, help="playback speed multiplier")
    p.add_argument("--spread", type=float, default=0.6, help="deformation strength 0..1 (visual fan-out)")
    p.add_argument("--dry-run", action="store_true", help="build only, no viewer")
    return p.parse_args()


def main():
    args = parse_args()
    cfg, scene, demo, aug_demos, points = build(args.cdf, args.steps, args.n, args.spread)

    # precompute EE traces (original first, then augmented)
    trajectories = [("original", demo.q)] + [(f"aug {i+1}", d.q) for i, d in enumerate(aug_demos)]
    traces = [ee_trace(scene, q) for _, q in trajectories]
    colors = [[0.1, 0.9, 0.25, 0.9]] + aug_colors(len(aug_demos))

    print(f"DIVAS visualization: 1 original + {len(aug_demos)} augmented demos, "
          f"{len(points)} obstacle points (CDF: {args.cdf})")
    if args.dry_run:
        print("dry-run: built traces", [t.shape for t in traces[:3]], "... (no viewer)")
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
                    scene.set_arm_qpos(q)
                    scene.forward()
                    draw_overlay(viewer, traces, colors, points, idx, scene.ee_position())
                    viewer.sync()
                    time.sleep(dt)
                time.sleep(0.3)


if __name__ == "__main__":
    main()
