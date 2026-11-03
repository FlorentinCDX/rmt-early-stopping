import numpy as np
from rmt_es import simulate as sim, theory as th

ISO = th.two_block(lam_minus=1.0)


def test_semicircle_edge():
    # isotropic, t -> inf: S = Gamma + Gamma', sigma = 2 -> semicircle edge 2 sqrt(2)
    assert np.isclose(th.upper_edge(np.array([1e3]), *ISO, 1.0)[0], 2 * np.sqrt(2), atol=1e-4)


def test_bbp_threshold_and_overlap():
    # rank-one BBP with spike 2 theta and sigma = 2: theta_c = sqrt(2)/2, at theta = 1: xi = 3, q = 1/2
    assert np.isclose(th.theta_c(np.array([1e3]), *ISO, 1.0)[0][0], np.sqrt(2) / 2, atol=2e-3)
    xi, q = th.outlier(1.0, np.array([1e3]), *ISO, 1.0)
    assert np.isclose(xi[0], 3.0, atol=1e-3) and np.isclose(q[0], 0.5, atol=1e-3)


def test_overlap_matches_simulation():
    t = np.array([5.0])
    _, q_th = th.outlier(4.0, t, *th.two_block(), 1.0)
    rng = np.random.default_rng(0)
    q_sim = np.mean([sim.top_overlap(*sim.flow(sim.two_block_mu(600), 4.0, t, rng))[1] for _ in range(3)])
    assert abs(q_sim - q_th[0]) < 0.05


def test_null_block_reduces_to_two_block():
    # gamma -> 1 from below: the null block vanishes
    t = np.array([3.0])
    a = th.theta_c(t, *th.two_block(gamma=1 - 1e-9), 1 - 1e-9)[0]
    b = th.theta_c(t, *th.two_block(), 1.0)[0]
    assert np.isclose(a, b, rtol=1e-4)
