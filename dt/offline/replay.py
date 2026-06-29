from __future__ import annotations

import time

import numpy as np

from franka_env.env.franka_scene import FrankaScene
from franka_env.env.markers import add_sphere_marker, draw_polyline
from franka_env.env.mujoco_viewer import ViewerOverlay, launch_passive


def ee_trace(scene: FrankaScene, q_traj: np.ndarray) -> np.ndarray:
    out = []
    for q in q_traj:
        scene.set_arm_qpos(q)
        scene.forward()
        out.append(scene.ee_position().copy())
    return np.asarray(out)


def aug_colors(k: int) -> list[list[float]]:
    return [[0.1, 0.5 + 0.5 * i / max(k - 1, 1), 1.0, 0.5] for i in range(k)]


def draw_overlay(
    viewer,
    traces,
    colors,
    obstacle_pts,
    goal_ee,
    highlight,
    current_pos,
    obstacle_sphere=None,
    obstacle_alpha: float = 1.0,
):
    scene = viewer.user_scn
    scene.ngeom = 0
    if obstacle_sphere is None:
        for point in obstacle_pts:
            add_sphere_marker(scene, point, 0.012, [1.0, 0.2, 0.2, 0.9])
    else:
        center, radius = obstacle_sphere
        add_sphere_marker(scene, center, radius, [1.0, 0.15, 0.15, obstacle_alpha])
    for goal in goal_ee:
        add_sphere_marker(scene, goal, 0.02, [0.9, 0.2, 0.9, 0.9])
    for i, (trace, color) in enumerate(zip(traces, colors)):
        if i == highlight:
            continue
        draw_polyline(
            scene,
            trace,
            line_rgba=color,
            point_rgba=color,
            point_size=0.0,
            line_width=0.004,
            point_stride=0,
            max_points=30,
        )
    if 0 <= highlight < len(traces):
        draw_polyline(
            scene,
            traces[highlight],
            line_rgba=[1.0, 0.85, 0.1, 0.95],
            point_rgba=[1.0, 0.85, 0.1, 0.95],
            point_size=0.0,
            line_width=0.008,
            point_stride=0,
            max_points=60,
        )
    if current_pos is not None:
        add_sphere_marker(scene, current_pos, 0.018, [1.0, 0.05, 0.05, 1.0])


def replay_trajectories(
    cfg,
    scene: FrankaScene,
    demo,
    composed,
    points: np.ndarray,
    goal_ee: np.ndarray,
    speed: float,
    obstacle_center: np.ndarray | None = None,
    obstacle_radius: float | None = None,
    obstacle_alpha: float = 1.0,
):
    originals = list(demo) if isinstance(demo, (list, tuple)) else [demo]
    original_labels = ["original"] if len(originals) == 1 else [f"original start {i + 1}" for i in range(len(originals))]
    trajectories = [(label, d.q) for label, d in zip(original_labels, originals)]
    trajectories += [(f"composed {i + 1}", d.q) for i, d in enumerate(composed)]
    traces = [ee_trace(scene, q) for _, q in trajectories]
    colors = [[0.1, 0.9, 0.25, 0.9] for _ in originals] + aug_colors(len(composed))
    obstacle_sphere = None
    if obstacle_center is not None and obstacle_radius is not None:
        obstacle_sphere = (obstacle_center, obstacle_radius)

    scene.reset(originals[0].q[0])
    with launch_passive(scene) as viewer:
        ViewerOverlay(scene, cfg.environment.viewer).configure_camera(viewer)
        dt = originals[0].dt / max(speed, 1e-3)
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
                    draw_overlay(
                        viewer,
                        traces,
                        colors,
                        points,
                        goal_ee,
                        idx,
                        scene.ee_position(),
                        obstacle_sphere,
                        obstacle_alpha,
                    )
                    viewer.sync()
                    time.sleep(dt)
