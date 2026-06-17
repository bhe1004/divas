import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dt_algo.basic_ds.linear_ds import (
    AffineDiffeomorphism,
    DiffeomorphicTransformedDS,
    LinearDSConfig,
    LinearPointAttractorDS,
)
from dt_algo.diffeomorphic_transform import (
    FiniteTubeGoalDiffeomorphism,
    FiniteTubeGoalDiffeomorphismConfig,
    FlowGoalDiffeomorphism,
    FlowGoalDiffeomorphismConfig,
    PullbackGoalDiffeomorphicDS,
)
from config_loader import load_configs
from dt_algo.algorithm import DSAlgorithm


def make_linear_ds():
    return LinearPointAttractorDS(LinearDSConfig(lambda_gain=2.0))


def make_affine_diffeomorphism():
    A = np.array(
        [
            [1.4, 0.2, 0.0],
            [0.1, 0.9, -0.3],
            [0.0, 0.25, 1.2],
        ]
    )
    b = np.array([0.3, -0.2, 0.1])
    return AffineDiffeomorphism(A, b)


def test_linear_velocity_at_goal_is_zero():
    ds = make_linear_ds()
    goal = np.array([0.3, -0.1, 0.5])
    np.testing.assert_allclose(ds.velocity(goal, goal), np.zeros(3))


def test_linear_velocity_points_toward_goal():
    ds = make_linear_ds()
    x = np.array([1.0, -0.2, 0.4])
    goal = np.array([0.2, 0.1, 0.9])
    direction = goal - x
    assert ds.velocity(x, goal) @ direction > 0.0


def test_linear_jacobian_is_negative_scaled_identity():
    ds = make_linear_ds()
    np.testing.assert_allclose(ds.jacobian(dim=3), -2.0 * np.eye(3))


def test_linear_symmetric_jacobian_eigenvalues_are_negative():
    ds = make_linear_ds()
    jac = ds.jacobian(dim=3)
    symmetric = 0.5 * (jac + jac.T)
    assert np.all(np.linalg.eigvalsh(symmetric) < 0.0)


def test_linear_lyapunov_derivative_is_negative_away_from_goal():
    ds = make_linear_ds()
    x = np.array([0.8, -0.4, 0.2])
    goal = np.array([0.1, 0.0, 0.6])
    assert ds.lyapunov_derivative(x, goal) < 0.0


def test_linear_flow_decreases_distance_to_goal():
    ds = make_linear_ds()
    x0 = np.array([0.8, -0.4, 0.2])
    goal = np.array([0.1, 0.0, 0.6])
    xt = ds.flow(x0, goal, t=0.7)
    assert np.linalg.norm(xt - goal) < np.linalg.norm(x0 - goal)


def test_linear_inverse_flow_reconstructs_initial_state():
    ds = make_linear_ds()
    x0 = np.array([0.8, -0.4, 0.2])
    goal = np.array([0.1, 0.0, 0.6])
    xt = ds.flow(x0, goal, t=0.7)
    np.testing.assert_allclose(ds.inverse_flow(xt, goal, t=0.7), x0)


def test_linear_flow_matches_analytical_solution():
    ds = make_linear_ds()
    x0 = np.array([0.8, -0.4, 0.2])
    goal = np.array([0.1, 0.0, 0.6])
    t = 0.7
    expected = goal + np.exp(-2.0 * t) * (x0 - goal)
    np.testing.assert_allclose(ds.flow(x0, goal, t), expected)


def test_affine_inverse_forward_reconstructs_x():
    diffeo = make_affine_diffeomorphism()
    x = np.array([0.4, -0.5, 1.2])
    np.testing.assert_allclose(diffeo.inverse(diffeo.forward(x)), x)


def test_affine_forward_inverse_reconstructs_z():
    diffeo = make_affine_diffeomorphism()
    z = np.array([0.4, -0.5, 1.2])
    np.testing.assert_allclose(diffeo.forward(diffeo.inverse(z)), z)


def test_affine_jacobian_and_metric():
    diffeo = make_affine_diffeomorphism()
    np.testing.assert_allclose(diffeo.jacobian(), diffeo.A)
    np.testing.assert_allclose(diffeo.metric(), diffeo.A.T @ diffeo.A)


def test_affine_invalid_matrix_raises_value_error():
    assert_raises_value_error("square", AffineDiffeomorphism, np.ones((2, 3)), np.ones(2))
    assert_raises_value_error(
        "invertible",
        AffineDiffeomorphism,
        np.array([[1.0, 2.0], [2.0, 4.0]]),
        np.ones(2),
    )


def test_transformed_velocity_at_goal_is_zero():
    transformed = DiffeomorphicTransformedDS(make_linear_ds(), make_affine_diffeomorphism())
    goal = np.array([0.3, -0.1, 0.5])
    np.testing.assert_allclose(transformed.velocity(goal, goal), np.zeros(3), atol=1e-12)


def test_transformed_ds_converges_to_x_space_goal():
    transformed = DiffeomorphicTransformedDS(make_linear_ds(), make_affine_diffeomorphism())
    x0 = np.array([0.8, -0.4, 0.2])
    goal = np.array([0.1, 0.0, 0.6])
    xt = transformed.flow(x0, goal, t=1.0)
    assert np.linalg.norm(xt - goal) < np.linalg.norm(x0 - goal)


def test_transformed_pullback_lyapunov_derivative_is_negative():
    transformed = DiffeomorphicTransformedDS(make_linear_ds(), make_affine_diffeomorphism())
    x = np.array([0.8, -0.4, 0.2])
    goal = np.array([0.1, 0.0, 0.6])
    assert transformed.lyapunov_derivative(x, goal) < 0.0


def test_transformed_trajectory_correspondence():
    base = make_linear_ds()
    diffeo = make_affine_diffeomorphism()
    transformed = DiffeomorphicTransformedDS(base, diffeo)
    x0 = np.array([0.8, -0.4, 0.2])
    goal = np.array([0.1, 0.0, 0.6])
    t = 0.7
    z_base = base.flow(diffeo.forward(x0), diffeo.forward(goal), t)
    x_transformed = transformed.flow(x0, goal, t)
    np.testing.assert_allclose(diffeo.forward(x_transformed), z_base)


def test_transformed_inverse_flow_reconstructs_initial_state():
    transformed = DiffeomorphicTransformedDS(make_linear_ds(), make_affine_diffeomorphism())
    x0 = np.array([0.8, -0.4, 0.2])
    goal = np.array([0.1, 0.0, 0.6])
    t = 0.7
    xt = transformed.flow(x0, goal, t)
    np.testing.assert_allclose(transformed.inverse_flow(xt, goal, t), x0)


def test_affine_transformed_vector_field_matches_linear_field():
    base = make_linear_ds()
    diffeo = make_affine_diffeomorphism()
    transformed = DiffeomorphicTransformedDS(base, diffeo)
    x = np.array([0.8, -0.4, 0.2])
    goal = np.array([0.1, 0.0, 0.6])
    expected = diffeo.A_inv @ (base.config.lambda_gain * (diffeo.forward(goal) - diffeo.forward(x)))
    np.testing.assert_allclose(transformed.velocity(x, goal), expected)
    np.testing.assert_allclose(transformed.velocity(x, goal), base.velocity(x, goal))


def test_flow_goal_diffeomorphism_maps_target_goal_to_base_goal():
    base_goal = np.array([0.3, -0.3, 0.5])
    target_goal = np.array([0.45, -0.15, 0.55])
    diffeo = FlowGoalDiffeomorphism(base_goal, target_goal)
    np.testing.assert_allclose(diffeo.forward(target_goal), base_goal, atol=1e-12)


def test_flow_goal_diffeomorphism_inverse_is_reverse_time_flow():
    base_goal = np.array([0.3, -0.3, 0.5])
    target_goal = np.array([0.45, -0.15, 0.55])
    diffeo = FlowGoalDiffeomorphism(base_goal, target_goal)
    y = np.array([0.2, 0.1, 0.62])
    np.testing.assert_allclose(diffeo.inverse(diffeo.forward(y)), y, atol=1e-8)


def test_flow_goal_diffeomorphism_has_positive_grid_jacobian_determinant():
    base_goal = np.array([0.3, -0.3, 0.5])
    target_goal = np.array([0.45, -0.15, 0.55])
    diffeo = FlowGoalDiffeomorphism(
        base_goal,
        target_goal,
        FlowGoalDiffeomorphismConfig(radius=0.1, integration_steps=32),
    )
    xs = np.linspace(0.1, 0.7, 4)
    ys = np.linspace(-0.5, 0.2, 4)
    zs = np.linspace(0.35, 0.7, 3)
    for x in xs:
        for y in ys:
            for z in zs:
                assert diffeo.det_jacobian(np.array([x, y, z])) > 0.0


def test_finite_tube_goal_diffeomorphism_maps_target_goal_to_base_goal():
    base_goal = np.array([0.3, -0.3, 0.5])
    target_goal = np.array([0.45, -0.15, 0.55])
    diffeo = FiniteTubeGoalDiffeomorphism(base_goal, target_goal)
    np.testing.assert_allclose(diffeo.forward(target_goal), base_goal, atol=1e-12)


def test_finite_tube_goal_diffeomorphism_inverse_is_reverse_time_flow():
    base_goal = np.array([0.3, -0.3, 0.5])
    target_goal = np.array([0.45, -0.15, 0.55])
    diffeo = FiniteTubeGoalDiffeomorphism(base_goal, target_goal)
    y = np.array([0.2, 0.1, 0.62])
    np.testing.assert_allclose(diffeo.inverse(diffeo.forward(y)), y, atol=1e-8)


def test_finite_tube_is_localized_along_centerline():
    base_goal = np.array([0.3, -0.3, 0.5])
    target_goal = np.array([0.45, -0.15, 0.55])
    infinite = FlowGoalDiffeomorphism(base_goal, target_goal)
    finite = FiniteTubeGoalDiffeomorphism(
        base_goal,
        target_goal,
        FiniteTubeGoalDiffeomorphismConfig(parallel_margin=0.05),
    )
    direction = (base_goal - target_goal) / np.linalg.norm(base_goal - target_goal)
    far_before_target = target_goal - 0.5 * direction
    infinite_move = np.linalg.norm(infinite.forward(far_before_target) - far_before_target)
    finite_move = np.linalg.norm(finite.forward(far_before_target) - far_before_target)
    assert finite_move < 0.01 * infinite_move


def test_pullback_goal_ds_velocity_zero_at_relocated_goal():
    base_goal = np.array([0.3, -0.3, 0.5])
    target_goal = np.array([0.45, -0.15, 0.55])
    ds = PullbackGoalDiffeomorphicDS(make_linear_ds(), FlowGoalDiffeomorphism(base_goal, target_goal))
    np.testing.assert_allclose(ds.velocity(target_goal), np.zeros(3), atol=1e-12)


def test_pullback_goal_ds_lyapunov_derivative_is_negative():
    base_goal = np.array([0.3, -0.3, 0.5])
    target_goal = np.array([0.45, -0.15, 0.55])
    ds = PullbackGoalDiffeomorphicDS(make_linear_ds(), FlowGoalDiffeomorphism(base_goal, target_goal))
    y = np.array([0.25, 0.2, 0.48])
    assert ds.lyapunov_derivative(y) < 0.0


def make_joint_diffeomorphism():
    base_q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
    target_q = base_q + np.array([0.6, 0.1, -0.2, 0.3, 0.15, -0.1, 0.2])
    return base_q, target_q, FlowGoalDiffeomorphism(base_q, target_q, FlowGoalDiffeomorphismConfig(radius=0.6))


def test_joint_diffeomorphism_maps_target_q_to_base_q():
    base_q, target_q, diffeo = make_joint_diffeomorphism()
    np.testing.assert_allclose(diffeo.forward(target_q), base_q, atol=1e-12)


def test_joint_diffeomorphism_inverse_reconstructs_config():
    _, _, diffeo = make_joint_diffeomorphism()
    q = np.array([0.2, -0.7, 0.1, -2.1, 0.05, 1.4, 0.6])
    np.testing.assert_allclose(diffeo.inverse(diffeo.forward(q)), q, atol=1e-8)


def test_joint_pullback_ds_velocity_zero_at_target_q():
    base_q, target_q, diffeo = make_joint_diffeomorphism()
    ds = PullbackGoalDiffeomorphicDS(make_linear_ds(), diffeo)
    np.testing.assert_allclose(ds.velocity(target_q), np.zeros(7), atol=1e-12)


def test_joint_pullback_ds_converges_to_target_q():
    base_q, target_q, diffeo = make_joint_diffeomorphism()
    ds = PullbackGoalDiffeomorphicDS(make_linear_ds(), diffeo)
    q = np.array([0.3, -0.6, 0.2, -2.0, -0.1, 1.3, 0.9])
    dt = 0.01
    for _ in range(6000):
        q = q + dt * ds.velocity(q)
        if np.linalg.norm(q - target_q) < 1e-3:
            break
    assert np.linalg.norm(q - target_q) < 1e-3


def test_joint_pullback_matches_natural_gradient_identity():
    base_q, target_q, diffeo = make_joint_diffeomorphism()
    base = make_linear_ds()
    ds = PullbackGoalDiffeomorphicDS(base, diffeo)
    q = np.array([0.25, -0.65, 0.15, -2.05, 0.0, 1.35, 0.7])
    jac = diffeo.jacobian(q)
    x = diffeo.forward(q)
    f_base = base.velocity(x, base_q)
    v_impl = ds.velocity(q)
    metric = jac.T @ jac
    grad_x_phi = jac.T @ (x - base_q)
    v_natgrad = -np.linalg.solve(metric, base.config.lambda_gain * grad_x_phi)
    np.testing.assert_allclose(v_impl, v_natgrad, atol=1e-10)


def test_default_algorithm_config_selects_finite_tube():
    cfg = load_configs()
    algo = DSAlgorithm(cfg.algorithm)
    assert isinstance(algo.ds.diffeomorphism, FiniteTubeGoalDiffeomorphism)


def assert_raises_value_error(message_substring, fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        assert message_substring in str(exc)
        return
    raise AssertionError("Expected ValueError was not raised.")


if __name__ == "__main__":
    test_functions = [
        value
        for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    for test_fn in test_functions:
        test_fn()
    print(f"passed {len(test_functions)} tests")
