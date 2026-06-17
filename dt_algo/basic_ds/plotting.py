from pathlib import Path
import os

import numpy as np


def plot_ds_3d(ds, start, goal, ds_path, ee_trace, save_path, grid_shape=(8, 8, 6), margin=0.08):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("3D DS plotting requires matplotlib. Install it with `python -m pip install matplotlib`.") from exc

    start = np.asarray(start, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    ds_path = np.asarray(ds_path, dtype=np.float64)
    ee_trace = np.asarray(ee_trace, dtype=np.float64)

    points = [start[None, :], goal[None, :]]
    if ds_path.size:
        points.append(ds_path.reshape(-1, 3))
    if ee_trace.size:
        points.append(ee_trace.reshape(-1, 3))
    all_points = np.vstack(points)
    mins = all_points.min(axis=0) - margin
    maxs = all_points.max(axis=0) + margin

    xs = np.linspace(mins[0], maxs[0], grid_shape[0])
    ys = np.linspace(mins[1], maxs[1], grid_shape[1])
    zs = np.linspace(mins[2], maxs[2], grid_shape[2])
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    field_points = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    velocities = np.asarray([ds.velocity(p, goal) for p in field_points])

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.quiver(
        field_points[:, 0],
        field_points[:, 1],
        field_points[:, 2],
        velocities[:, 0],
        velocities[:, 1],
        velocities[:, 2],
        length=0.04,
        normalize=True,
        color="0.65",
        alpha=0.45,
    )

    if len(ds_path) > 0:
        ax.plot(ds_path[:, 0], ds_path[:, 1], ds_path[:, 2], color="#1f77b4", linewidth=2.5, label="DS target")
    if len(ee_trace) > 0:
        ax.plot(ee_trace[:, 0], ee_trace[:, 1], ee_trace[:, 2], color="#ffb000", linewidth=2.0, label="Actual EE")

    ax.scatter(start[0], start[1], start[2], color="#2ca02c", s=70, label="Start")
    ax.scatter(goal[0], goal[1], goal[2], color="#d62728", s=80, label="Goal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title("Point-Attractor Velocity DS Tracking")
    ax.legend(loc="best")
    _set_axes_equal(ax, mins, maxs)
    fig.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    return save_path


def plot_joint_ds(q_trace, q_path, target_q, save_path):
    """Plot joint-space convergence of a C-space DS rollout.

    q_trace : measured arm joint trajectory, shape (T, dof).
    q_path  : commanded joint references, shape (S, dof).
    target_q: joint goal configuration, shape (dof,).
    """
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Joint DS plotting requires matplotlib. Install it with `python -m pip install matplotlib`.") from exc

    q_trace = np.asarray(q_trace, dtype=np.float64)
    target_q = np.asarray(target_q, dtype=np.float64)
    dof = target_q.shape[0]
    steps = np.linspace(0.0, 1.0, len(q_trace))

    fig, (ax_q, ax_err) = plt.subplots(1, 2, figsize=(13, 5))
    cmap = plt.get_cmap("tab10")
    for j in range(dof):
        color = cmap(j % 10)
        ax_q.plot(steps, q_trace[:, j], color=color, linewidth=1.8, label=f"joint {j + 1}")
        ax_q.axhline(target_q[j], color=color, linestyle="--", linewidth=1.0, alpha=0.6)
    ax_q.set_xlabel("normalised rollout")
    ax_q.set_ylabel("joint angle [rad]")
    ax_q.set_title("Joint trajectories converging to target_q (dashed)")
    ax_q.legend(loc="best", fontsize=8, ncol=2)

    err = np.linalg.norm(q_trace - target_q[None, :], axis=1)
    ax_err.semilogy(steps, np.maximum(err, 1e-12), color="#d62728", linewidth=2.0)
    ax_err.set_xlabel("normalised rollout")
    ax_err.set_ylabel(r"$\|q - q^*\|$ [rad]")
    ax_err.set_title("C-space convergence (Lyapunov-style decay)")
    ax_err.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    return save_path


def _set_axes_equal(ax, mins, maxs):
    centers = 0.5 * (mins + maxs)
    radius = 0.5 * np.max(maxs - mins)
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)
