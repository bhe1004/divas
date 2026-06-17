import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config_loader import load_configs
from dt_algo.algorithm import JOINT, DSAlgorithm
from dt_algo.basic_ds.plotting import plot_ds_3d, plot_joint_ds
from franka_env.environment import FrankaEnvironment
from franka_env.env.mujoco_viewer import launch_passive
from franka_env.recording import EpisodeRecorder, make_writer


def parse_args():
    parser = argparse.ArgumentParser(description="Diffeomorphic DS robot demo (configured via JSON).")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional directory with override json files "
        "(experiment.json / algorithm.json / environment.json / observation.json).",
    )
    return parser.parse_args()


def make_start_positions(base_pos, n_starts, jitter_xyz, seed):
    base_pos = np.asarray(base_pos, dtype=np.float64)
    jitter_xyz = np.asarray(jitter_xyz, dtype=np.float64)
    if np.any(jitter_xyz < 0):
        raise ValueError("start jitter values must be non-negative.")
    rng = np.random.default_rng(seed)
    offsets = rng.uniform(-jitter_xyz, jitter_xyz, size=(n_starts, 3))
    return [base_pos + offset for offset in offsets]


def print_trial_header(algo, trial_idx, n_trials, start, max_steps):
    print("\n" + "-" * 58)
    print(f"  Trial {trial_idx}/{n_trials}  mode={algo.mode}")
    print(f"  start_ee={np.round(start, 3)}  max_steps={max_steps}")
    if algo.mode == JOINT:
        print(f"  [joint DS] target_q={np.round(algo.goal, 3)}  max_joint_speed={algo.max_velocity:.3f}rad/s")
        if algo.uses_diffeomorphism:
            d = algo.ds.diffeomorphism
            margin = getattr(d, "parallel_margin", None)
            margin_text = "" if margin is None else f"  parallel_margin={margin:.3f}rad"
            print(
                f"  [joint diffeo] type={type(d).__name__}  base_q={np.round(d.base_goal, 3)}  "
                f"radius={d.radius:.3f}rad{margin_text}  flow_steps={d.integration_steps}"
            )
    else:
        print(f"  [task DS] goal={np.round(algo.goal, 3)}  max_speed={algo.max_velocity:.3f}m/s")
        if algo.uses_diffeomorphism:
            d = algo.ds.diffeomorphism
            margin = getattr(d, "parallel_margin", None)
            margin_text = "" if margin is None else f"  parallel_margin={margin:.3f}"
            print(
                f"  [task diffeo] type={type(d).__name__}  base_goal={np.round(d.base_goal, 3)}  "
                f"radius={d.radius:.3f}{margin_text}  flow_steps={d.integration_steps}"
            )
    print("-" * 58)


def save_plot(algo, traj, plot_cfg, plot_path, converged):
    status = "converged" if converged else "not converged"
    try:
        if algo.mode == JOINT:
            plot_joint_ds(traj["q_trace"], traj["q_path"], algo.goal, plot_path)
        else:
            plot_ds_3d(
                algo.ds,
                traj["start_pos"],
                algo.goal,
                traj["ee_path"],
                traj["ee_trace"],
                plot_path,
                grid_shape=plot_cfg.plot_grid_shape,
                margin=plot_cfg.plot_margin,
            )
        print(f"  [DS plot] {plot_path}  ({status})")
    except ImportError as exc:
        print(f"  [DS plot skipped] {exc}  ({status})")


def run_trials(cfg, env, algo, writer):
    exp = cfg.experiment
    starts = make_start_positions(exp.start_ee_base, exp.n_trials, exp.start_jitter_xyz, exp.seed)
    max_steps = max(1, int(exp.max_duration * env.control_rate))

    print("\n" + "=" * 58)
    print("  Diffeomorphic DS  (3-layer: algorithm / environment / observation)")
    print(f"  mode={algo.mode}  trials={exp.n_trials}  speed={exp.speed}x")
    print(f"  obstacles={len(cfg.environment.obstacles)}  record={'on' if writer else 'off'}")
    print("=" * 58)

    with launch_passive(env.scene) as viewer:
        env.set_viewer(viewer)
        for trial_idx, start in enumerate(starts, start=1):
            if not env.viewer_running():
                break
            obs = env.reset_to_ee(start)
            algo.reset(obs)
            traj0 = env.trajectory()
            if algo.mode == JOINT:
                env.prepare_ghosts(traj0["start_q"], algo.goal)
            print_trial_header(algo, trial_idx, exp.n_trials, traj0["start_pos"], max_steps)

            recorder = EpisodeRecorder() if writer else None
            if recorder is not None:
                recorder.add(obs)

            converged = False
            for _ in range(max_steps):
                if not env.viewer_running():
                    break
                action = algo.act(obs)
                obs = env.step(action)
                if recorder is not None:
                    recorder.add(obs, action)
                if algo.is_done(obs):
                    converged = True
                    break

            env.hold()
            traj = env.trajectory()
            print(f"  result: {'converged' if converged else 'timeout'}")
            if exp.plot_enabled:
                plot_path = exp.plot_output_dir / f"trial_{trial_idx:03d}.png"
                save_plot(algo, traj, exp, plot_path, converged)
            if writer is not None:
                writer.write_episode(recorder.build_episode(), trial_idx - 1)

    if writer is not None:
        writer.close()


def main():
    args = parse_args()
    cfg = load_configs(args.config)
    env = FrankaEnvironment(cfg.environment, cfg.observation, cfg.algorithm.mode)
    # Playback speed is an experiment-level knob.
    env.overlay.config = dataclasses.replace(env.overlay.config, speed=cfg.experiment.speed)
    algo = DSAlgorithm(cfg.algorithm)
    writer = (
        make_writer(cfg.experiment.record_format, cfg.experiment.record_output_dir)
        if cfg.experiment.record_enabled
        else None
    )
    run_trials(cfg, env, algo, writer)


if __name__ == "__main__":
    main()
