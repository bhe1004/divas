import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dt.core import RoleContext, SplineDemoSource
from dt.offline.compose import ComposedOfflineAugmenter, OfflineDTComposer, relocate_goal
from dt.offline.config import load_offline_config
from dt.offline.demo import OfflineDemoBuilder
from dt.offline.goals import sample_uniform_goal_offsets
from dt.offline.obstacles import make_sphere_point_cloud
from dt.roles import TargetRelocationConfig, TargetRelocationDT, TargetRelocationRole


def finite_jacobian(fn, x, h=1e-6):
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros((x.shape[0], x.shape[0]))
    for i in range(x.shape[0]):
        e = np.zeros_like(x)
        e[i] = h
        out[:, i] = (fn(x + e) - fn(x - e)) / (2.0 * h)
    return out


def test_target_dt_inverse_and_jacobian():
    base = np.array([0.0, -0.3, 0.1, -1.0, 0.0, 0.5, 0.2])
    target = base + np.array([0.25, -0.1, 0.15, 0.05, -0.08, 0.04, -0.1])
    dt = TargetRelocationDT(
        base,
        target,
        TargetRelocationConfig(radius=0.7, finite_tube=True, integration_steps=32),
    )
    np.testing.assert_allclose(dt.forward(target), base, atol=1e-10)
    q = base + np.array([0.1, 0.2, -0.05, 0.1, 0.03, -0.02, 0.08])
    np.testing.assert_allclose(dt.inverse(dt.forward(q)), q, atol=1e-8)
    _, jac = dt.forward_and_jacobian(q)
    np.testing.assert_allclose(jac, finite_jacobian(dt.forward, q), atol=1e-5)


def test_offline_relocate_goal_preserves_start_and_moves_goal():
    demo = SplineDemoSource(
        np.zeros(7),
        np.array([0.4, -0.2, 0.1, -0.1, 0.05, 0.0, 0.08]),
        n_steps=32,
        dt=0.02,
    ).sample()
    target = demo.goal + np.array([0.08, -0.03, 0.02, 0.0, -0.01, 0.02, 0.0])
    relocated = relocate_goal(demo, target, warp_radius=0.25, parallel_margin=0.15, flow_steps=24)

    np.testing.assert_allclose(relocated.q[0], demo.q[0], atol=2e-4)
    np.testing.assert_allclose(relocated.q[-1], target, atol=1e-10)
    assert relocated.q.shape == demo.q.shape == relocated.qd.shape
    assert np.all(np.isfinite(relocated.qd))


def test_composed_offline_switches_can_disable_roles():
    demo = SplineDemoSource(
        np.zeros(7),
        np.array([0.3, -0.1, 0.2, -0.2, 0.1, 0.05, 0.0]),
        n_steps=24,
        dt=0.02,
    ).sample()
    goals = [
        demo.goal + np.array([0.06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        demo.goal + np.array([0.0, -0.04, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]
    points = np.zeros((0, 3), dtype=np.float64)

    target_only = ComposedOfflineAugmenter(None, use_obstacle=False).augment(demo, points, goals)
    assert len(target_only) == len(goals)
    for out, goal in zip(target_only, goals):
        np.testing.assert_allclose(out.q[-1], goal, atol=1e-10)

    original_only = ComposedOfflineAugmenter(None, use_target=False, use_obstacle=False).augment(demo, points, goals)
    assert len(original_only) == 1
    np.testing.assert_allclose(original_only[0].q, demo.q)

    try:
        ComposedOfflineAugmenter(None, use_obstacle=True)
    except ValueError:
        pass
    else:
        raise AssertionError("obstacle DT must require a CDF field")


def test_make_start_demos_reuses_goal_with_different_starts():
    demo = SplineDemoSource(np.zeros(7), np.ones(7) * 0.2, n_steps=12, dt=0.02).sample()
    cfg = load_offline_config().demo
    cfg = type(cfg)(
        q_start=demo.start,
        q_goal=demo.goal,
        steps=demo.horizon,
        dt=demo.dt,
        n_starts=4,
        start_spread=0.05,
        start_seed=1,
    )
    demos = OfflineDemoBuilder(cfg).make_starts(demo)
    assert len(demos) == 4
    np.testing.assert_allclose(demos[0].q, demo.q)
    assert any(np.linalg.norm(d.q[0] - demo.q[0]) > 1e-6 for d in demos[1:])
    for d in demos:
        np.testing.assert_allclose(d.goal, demo.goal)


def test_sphere_point_cloud_samples_fixed_radius():
    center = np.array([0.4, -0.2, 0.7])
    radius = 0.12
    points = make_sphere_point_cloud(center, radius=radius, n_points=128, rng=np.random.default_rng(3))
    assert points.shape == (128, 3)
    np.testing.assert_allclose(np.linalg.norm(points - center[None, :], axis=1), radius, atol=1e-12)


def test_goal_offsets_are_uniform_inside_axis_ranges():
    offset_min = np.array([-0.12, -0.03, -0.2])
    offset_max = np.array([0.08, 0.1, 0.05])
    spread_scale = 1.5
    offsets = sample_uniform_goal_offsets(np.random.default_rng(7), 256, offset_min, offset_max, spread_scale)
    assert offsets.shape == (256, 3)
    assert np.all(offsets >= (spread_scale * offset_min)[None, :])
    assert np.all(offsets <= (spread_scale * offset_max)[None, :])


def test_role_composer_makes_target_dt_explicit():
    demo = SplineDemoSource(np.zeros(7), np.ones(7) * 0.1, n_steps=16, dt=0.02).sample()
    goals = [
        demo.goal + np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        demo.goal + np.array([0.0, -0.03, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]
    role = TargetRelocationRole(TargetRelocationConfig(radius=0.25, parallel_margin=0.15, integration_steps=24))
    out = OfflineDTComposer([role]).compose([demo], goals, RoleContext())
    assert len(out) == len(goals)
    for composed, goal in zip(out, goals):
        np.testing.assert_allclose(composed.goal, goal, atol=1e-10)


def test_offline_config_exposes_role_parameters():
    cfg = load_offline_config()
    np.testing.assert_allclose(cfg.target.relocation_config().radius, cfg.target.goal_warp_radius)
    assert cfg.obstacle.divas_config().d_safe == cfg.obstacle.d_safe
    assert cfg.obstacle.n_points > 0


def test_dt_package_has_no_legacy_imports():
    legacy_import = re.compile(r"^\s*(from|import)\s+(dt_algo|divas_aug|cdf_field)\b", re.MULTILINE)
    for path in (ROOT / "dt").rglob("*.py"):
        assert not legacy_import.search(path.read_text())


if __name__ == "__main__":
    tests = [
        value
        for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"passed {len(tests)} tests")
