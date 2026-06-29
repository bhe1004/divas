import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dt.offline import build_workspace_first_scenario, replay_trajectories


def parse_args():
    parser = argparse.ArgumentParser(description="Offline composed DT replay.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional directory with override json files.",
    )
    parser.add_argument(
        "--demo",
        type=str,
        default=None,
        help="Optional npz demonstration produced by the imitation stage.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Neural CDF checkpoint. Defaults to outputs/cdf/cdf_net.pt.",
    )
    parser.add_argument("--goals", type=int, default=10, help="number of new goals")
    parser.add_argument("--steps", type=int, default=100, help="default spline demo length when --demo is omitted")
    parser.add_argument("--starts", type=int, default=1, help="number of offline start poses")
    parser.add_argument("--speed", type=float, default=2.0, help="playback speed multiplier")
    parser.add_argument("--spread", type=float, default=1.0, help="workspace goal spread")
    parser.add_argument("--start-spread", type=float, default=0.15, help="joint-space start spread in radians")
    parser.add_argument("--no-target", action="store_true", help="disable target-relocation DT")
    parser.add_argument("--no-obstacle", action="store_true", help="disable obstacle-avoidance DT")
    parser.add_argument("--dry-run", action="store_true", help="build only, no viewer")
    return parser.parse_args()


def print_summary(result, checkpoint: str | None):
    target = "on" if result.use_target else "off"
    obstacle = "on" if result.use_obstacle else "off"
    cdf = "neural" if result.use_obstacle else "off"
    print(f"  composed {len(result.composed)}/{result.n_candidates} demos (target {target}, obstacle {obstacle})")
    print(
        f"composed DIVAS: 1 original + {len(result.composed)} composed demos, "
        f"{len(result.points)} obstacle pts, {result.n_goals} goals, {result.n_starts} starts (CDF: {cdf})"
    )
    if checkpoint is not None and result.use_obstacle:
        print(f"  checkpoint={checkpoint}")


def print_dry_run(result):
    if not result.composed:
        print("dry-run: no composed demos accepted; no viewer")
        return
    ends = np.array([trace[-1] for trace in result.traces[len(result.demos) :]])
    print(f"dry-run: composed EE endpoints span {np.ptp(ends, axis=0).round(3)} m; no viewer")


def main():
    args = parse_args()
    result = build_workspace_first_scenario(
        config_path=args.config,
        demo_path=args.demo,
        checkpoint=args.checkpoint,
        steps=args.steps,
        n_goals=args.goals,
        n_starts=args.starts,
        spread=args.spread,
        start_spread=args.start_spread,
        use_target=not args.no_target,
        use_obstacle=not args.no_obstacle,
    )
    print_summary(result, args.checkpoint)
    if args.dry_run:
        print_dry_run(result)
        return
    replay_trajectories(
        result.cfg,
        result.scene,
        result.demos,
        result.composed,
        result.points,
        result.goal_ee,
        args.speed,
        obstacle_center=result.obstacle_center,
        obstacle_radius=result.obstacle_radius,
    )


if __name__ == "__main__":
    main()
