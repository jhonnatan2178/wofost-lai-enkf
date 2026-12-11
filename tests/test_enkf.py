import numpy as np

from wofost_enkf.enkf import enkf_analysis, es_mda_update


def test_enkf_matches_kalman_filter_for_linear_gaussian_case():
    rng = np.random.default_rng(0)
    prior_mean, prior_var, obs, obs_var = 2.0, 1.0, 3.0, 0.5
    X = rng.normal(prior_mean, np.sqrt(prior_var), size=(20000, 1))
    Xa = enkf_analysis(X, np.array([obs]), np.array([[obs_var]]), np.eye(1), rng)
    k = prior_var / (prior_var + obs_var)
    assert abs(Xa.mean() - (prior_mean + k * (obs - prior_mean))) < 0.03
    assert abs(Xa.var() - (1 - k) * prior_var) < 0.03


def test_enkf_only_unobserved_state_moves_through_covariance():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 5000)
    X = np.column_stack([a, 2 * a + rng.normal(0, 0.1, 5000)])  # strongly correlated states
    Xa = enkf_analysis(X, np.array([1.0]), np.array([[0.01]]), np.array([[1.0, 0.0]]), rng)
    assert abs(Xa[:, 0].mean() - 1.0) < 0.05
    assert abs(Xa[:, 1].mean() - 2.0) < 0.1  # pulled along by the correlation


def test_es_mda_recovers_linear_parameter():
    rng = np.random.default_rng(2)
    t = np.linspace(0, 1, 15)
    true_slope = 3.0
    y = true_slope * t + rng.normal(0, 0.05, t.size)
    R = np.diag(np.full(t.size, 0.05 ** 2))
    theta = rng.normal(1.0, 1.0, size=(200, 1))
    for _ in range(4):
        theta = es_mda_update(theta, theta * t, y, R, alpha=4.0, rng=rng)
    assert abs(theta.mean() - true_slope) < 0.1
    assert theta.std() < 0.1
