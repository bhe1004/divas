"""Tests for the DIVAS augmentation skeleton (step B), using the stub CDF.

Covers the key risk — that the reused dt_algo flow engine produces a correct
Jacobian for our overridden vector field — plus pipeline shape/consistency and
the endpoint-preservation property.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cdf_field import AnalyticStubField
from divas_aug import DivasAugmenter, DivasConfig, SplineDemoSource
from divas_aug.deformation import build_context, build_deformation, sample_anchor
from divas_aug.generator import DeformationFieldDiffeomorphism, DemoLiftedField

Q_START = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
Q_GOAL = np.array([-0.147, -1.256, -0.777, -2.321, 0.047, 1.383, 0.541])


def _demo_and_field(steps=60):
    demo = SplineDemoSource(Q_START, Q_GOAL, n_steps=steps, dt=0.02).sample()
    q_mid = demo.q[demo.horizon // 2]
    obs = q_mid + 0.3 * np.array([1, -1, 1, 0, -1, 0, 1]) / np.sqrt(5)
    field = AnalyticStubField(obstacle_configs=obs[None, :])
    return demo, field, np.zeros((1, 3))


def test_stub_field_shapes():
    field = AnalyticStubField(np.zeros((1, 7)))
    d, g = field.query(np.ones(7), np.zeros((1, 3)))
    assert np.isscalar(d) and g.shape == (7,)
    d, g = field.query(np.ones((5, 7)), np.zeros((1, 3)))
    assert d.shape == (5,) and g.shape == (5, 7)


def test_inheritance_jacobian_matches_finite_diff():
    """The inherited RK4 variational-equation Jacobian must match finite-diff."""
    demo, field, points = _demo_and_field()
    ctx = build_context(demo, field, points, d_safe=0.5, beta=0.2)
    rng = np.random.default_rng(0)
    anchor = sample_anchor(ctx, field, points, rho=0.4, rng=rng)
    assert anchor is not None
    delta = build_deformation(ctx, anchor, lambda_d=1.0, lambda_a=0.5)
    lifted = DemoLiftedField(demo.q, delta, sigma_gamma=0.3,
                             protected_q=demo.q[[0, -1]], sigma_env=0.3)
    diffeo = DeformationFieldDiffeomorphism(lifted, flow_time=1.0, integration_steps=24)

    q = demo.q[demo.horizon // 3] + 0.05 * rng.standard_normal(7)
    _, J = diffeo.forward_and_jacobian(q)
    h = 1e-6
    Jfd = np.zeros((7, 7))
    for i in range(7):
        e = np.zeros(7); e[i] = h
        Jfd[:, i] = (diffeo.forward(q + e) - diffeo.forward(q - e)) / (2 * h)
    assert np.max(np.abs(J - Jfd)) < 1e-5


def test_endpoint_preservation():
    """Gate B(0)=B(T-1)=0 => W_k vanishes there => Φ fixes the demo endpoints."""
    demo, field, points = _demo_and_field()
    ctx = build_context(demo, field, points, d_safe=0.5, beta=0.2)
    rng = np.random.default_rng(1)
    anchor = sample_anchor(ctx, field, points, rho=0.4, rng=rng)
    delta = build_deformation(ctx, anchor, lambda_d=1.0, lambda_a=0.5)
    lifted = DemoLiftedField(demo.q, delta, sigma_gamma=0.3,
                             protected_q=demo.q[[0, -1]], sigma_env=0.3)
    diffeo = DeformationFieldDiffeomorphism(lifted)
    for t in (0, demo.horizon - 1):
        assert np.linalg.norm(diffeo.forward(demo.q[t]) - demo.q[t]) < 1e-6


def test_augment_pipeline():
    """End-to-end: produces demos with right shapes and consistent pushforward."""
    demo, field, points = _demo_and_field()
    cfg = DivasConfig(n_augmentations=8, seed=0)
    result = DivasAugmenter(field, cfg).augment(demo, points)
    assert len(result.demos) > 0
    for d in result.demos:
        assert d.q.shape == demo.q.shape == d.qd.shape
        fd = np.gradient(d.q, d.dt, axis=0)
        assert np.max(np.linalg.norm(d.qd - fd, axis=1)) < cfg.pushforward_tol


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all DIVAS skeleton tests passed")
