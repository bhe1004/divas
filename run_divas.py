"""DIVAS CLI: turn one demonstration into K collision-aware demonstrations.

Uses our trained neural CDF (cdf_field) by default; pass --cdf stub for the
analytic stand-in. The scene is a 3-D obstacle point cloud placed near the demo's
end-effector path (EE positions from our differentiable FK).

    PYTHONPATH= python run_divas.py            # neural CDF
    PYTHONPATH= python run_divas.py --cdf stub # analytic stand-in
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from divas_aug import DivasAugmenter, DivasConfig, SplineDemoSource, save_dataset

Q_START = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
Q_GOAL = np.array([-0.147, -1.256, -0.777, -2.321, 0.047, 1.383, 0.541])
CKPT = ROOT / "outputs/cdf/cdf_net.pt"


def ee_positions(q_traj: np.ndarray) -> np.ndarray:
    """EE (hand-frame) world positions along a joint trajectory, via our FK."""
    import torch
    from cdf_field.robot import FR3Kinematics, FRAME_NAMES
    kin = FR3Kinematics(device="cpu")
    _, t = kin.forward(torch.tensor(q_traj, dtype=torch.float64))
    return t[:, FRAME_NAMES.index("hand"), :].numpy()


def make_obstacle_points(center: np.ndarray, radius: float = 0.05, n: int = 64, seed: int = 0):
    """A small spherical cloud of obstacle points P_O around ``center``."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return center[None, :] + radius * v * rng.uniform(0.4, 1.0, (n, 1))


def parse_args():
    p = argparse.ArgumentParser(description="DIVAS single-demo augmentation.")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--cdf", choices=["neural", "stub"], default="neural")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--out", type=str, default="outputs/divas")
    p.add_argument("--steps", type=int, default=100)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = DivasConfig.load(args.config)
    demo = SplineDemoSource(Q_START, Q_GOAL, n_steps=args.steps, dt=0.02).sample()

    # obstacle near the EE path midpoint
    ee = ee_positions(demo.q)
    ee_mid = ee[len(ee) // 2]
    obstacle_center = ee_mid + np.array([0.0, 0.08, 0.0])  # offset to the side of the path
    points = make_obstacle_points(obstacle_center, radius=0.05, n=64)

    if args.cdf == "stub":
        from cdf_field import AnalyticStubField
        obstacle_config = demo.q[demo.horizon // 2] + 0.3 * np.array([1, -1, 1, 0, -1, 0, 1]) / np.sqrt(5)
        field = AnalyticStubField(obstacle_configs=obstacle_config[None, :])
    else:
        from cdf_field import NeuralCDFField
        if not CKPT.exists():
            raise SystemExit(f"No trained CDF at {CKPT}. Train first or use --cdf stub.")
        field = NeuralCDFField(CKPT)

    result = DivasAugmenter(field, cfg).augment(demo, points, n=args.n)

    print("=" * 60)
    print(f"  DIVAS augmentation  (CDF: {args.cdf})")
    print(f"  demo horizon={demo.horizon}  obstacle pts={len(points)}  EE-mid={np.round(ee_mid,3)}")
    print(f"  attempted={result.n_attempted}  accepted={len(result.demos)}  rejected={result.n_rejected}")
    if result.reports:
        clr = np.array([r["clearance"] for r in result.reports])
        pf = np.array([r["pushforward_error"] for r in result.reports])
        ep = max(float(np.linalg.norm(d.q[0] - demo.q[0]) + np.linalg.norm(d.q[-1] - demo.q[-1]))
                 for d in result.demos)
        d0, _ = field.query(demo.q, points)
        print(f"  demo min clearance     = {float(np.min(d0)):.3f} rad")
        print(f"  aug clearance(min/mean)= {clr.min():.3f}/{clr.mean():.3f} rad")
        print(f"  pushforward_error(max) = {pf.max():.2e}   endpoint drift(max) = {ep:.2e}")
    out_dir = ROOT / args.out
    save_dataset(result.demos, out_dir, points=points)
    print(f"  saved {len(result.demos)} demos -> {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
