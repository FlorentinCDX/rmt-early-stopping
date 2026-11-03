"""Deterministic (N -> infinity) theory: n-block Dyson equation, bulk edge, BBP threshold, outlier and overlap.

A covariance "block" p has a fraction w_p of the N directions, an eigenvalue mu_p of XX^T
(mu = lambda^2, mu = 0 for the gamma < 1 null space) and an init variance scale s_p (s = 1 is GOE).
Every function is vectorised over a 1-d array of times t.
"""
import numpy as np


def two_block(alpha=0.5, lam_minus=0.1, gamma=1.0):
    """Blocks of Sec. 2.3 (+ the frozen null block of App. B if gamma < 1)."""
    w, mu, s = [alpha, 1 - alpha], [1.0, lam_minus ** 2], [1.0, 1.0]
    if gamma < 1:
        w, mu, s = [alpha * gamma, (1 - alpha) * gamma, 1 - gamma], mu + [0.0], s + [1.0]
    return np.array(w), np.array(mu), np.array(s)


def inverse_cdf(u, beta, lo, hi):
    if beta == 1:
        return lo * (hi / lo) ** u
    a, b = lo ** (1 - beta), hi ** (1 - beta)
    return (a + u * (b - a)) ** (1 / (1 - beta))


def variance_profile(t, mu, s, gamma, paper=False):
    """sigma_pq(t) = (a_p + a_q)^2 s_p s_q + (c_p^2 + c_q^2) / gamma   (Eq. 12, App. B), shape (T, n, n).

    paper=True: the init term the published figures were made with, (a_p^2 + a_q^2) s_p s_q, i.e. an i.i.d.
    (non-symmetric) N(0, 1/N) A_init instead of GOE (fitted on the vector data of Figs 1-2, see README).
    """
    t = np.atleast_1d(t)[:, None]
    a = np.exp(-t * mu)
    c2 = np.divide((1 - a) ** 2, mu, out=np.zeros_like(a), where=mu > 0)
    init = a[:, :, None] ** 2 + a[:, None, :] ** 2 if paper else (a[:, :, None] + a[:, None, :]) ** 2
    return init * np.outer(s, s) + (c2[:, :, None] + c2[:, None, :]) / gamma


def stieltjes(z, w, sig, tol=1e-11, max_iter=20000):
    """Solve m_p = 1 / (z - sum_q w_q sig_pq m_q) by damped fixed point. z: (T, Z), sig: (T, n, n) -> m: (T, n, Z).

    Sign convention m ~ 1/z (Im m < 0 above the real axis); Eq. (13) as printed has the opposite sign.
    """
    z = np.asarray(z, dtype=complex)
    m = np.broadcast_to(1 / z[:, None, :], (z.shape[0], len(w), z.shape[1])).copy()
    for _ in range(max_iter):
        new = 0.5 * m + 0.5 / (z[:, None, :] - np.einsum("tpq,q,tqz->tpz", sig, w, m))
        if np.max(np.abs(new - m)) < tol:
            return new
        m = new
    return m


def density(x, t, w, mu, s, gamma, eta=1e-2, paper=False):
    """Bulk spectral density rho_t(x) (Eq. 14), shape (T, X)."""
    sig = variance_profile(t, mu, s, gamma, paper)
    z = np.broadcast_to(np.asarray(x) + 1j * eta, (sig.shape[0], np.size(x)))
    return -np.einsum("p,tpz->tz", w, stieltjes(z, w, sig, tol=1e-9, max_iter=5000).imag) / np.pi


def _newton(x, w, sig, m, iters=30):
    """Newton on 1/m_p - x + sum_q sig_pq w_q m_q = 0 for real x (T,), warm-started at m (T, n)."""
    for _ in range(iters):
        f = 1 / m - x[:, None] + np.einsum("tpq,q,tq->tp", sig, w, m)
        J = sig * w - np.eye(len(w)) / (m ** 2)[:, :, None]
        m = m - _solve(J, f)
    return m


def _solve(J, f):
    """Batched J^-1 f; a singular or non-finite J (a diverged Newton step) gives NaN, which _ok then rejects."""
    try:
        return np.linalg.solve(J, f[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        out = np.full_like(f, np.nan)
        for i in range(len(f)):
            if np.isfinite(J[i]).all() and np.linalg.cond(J[i]) < 1e15:
                out[i] = np.linalg.solve(J[i], f[i])
        return out


def _ok(x, w, sig, m):
    """Physical real branch: residual ~ 0, m > 0 and linearly stable (spectral radius of m^2 sig w < 1)."""
    f = np.abs(1 / m - x[:, None] + np.einsum("tpq,q,tq->tp", sig, w, m)).max(axis=1)
    finite = np.isfinite(m).all(axis=1) & np.isfinite(sig).all(axis=(1, 2))
    mf = np.where(finite[:, None], m, 0)
    rho = np.abs(np.linalg.eigvals(mf[:, :, None] ** 2 * np.where(finite[:, None, None], sig, 0) * w)).max(axis=1)
    return finite & (f < 1e-10) & (m.min(axis=1) > 0) & (rho < 1)


def _walk(x_to, w, sig, steps=200):
    """Follow the real branch m(x) from far right down to x_to (T,). Returns m and whether it stayed physical."""
    x_hi = 2 * np.sqrt((sig * w).sum(axis=2).max(axis=1)) + 1 + np.maximum(x_to, 0)
    m = np.tile(1 / x_hi[:, None], (1, len(w)))
    ok = np.ones(len(x_to), bool)
    for x in np.linspace(1, 0, steps + 1)[:, None] * (x_hi - x_to) + x_to:
        m_new = _newton(x, w, sig, m)
        good = _ok(x, w, sig, m_new)
        ok &= good
        m = np.where(good[:, None], m_new, m)
    return m, ok


def upper_edge(t, w, mu, s, gamma, steps=50, paper=False):
    """Exact upper bulk edge L+(t): the fold where the physical real Dyson branch stops existing (bisection).

    paper=True: the published rule (App. D), last point of a 4001-point grid where rho(x + 0.01i) > 1e-3.
    It overestimates L+ (Lorentzian tail of the 0.01i smoothing) and hence theta_c, e.g. 1.14 vs 0.71 at lam_-=1.
    """
    sig = variance_profile(t, mu, s, gamma, paper)
    if paper:
        x = np.linspace(-1, 1, 4001)[None, :] * (4 * np.sqrt(sig.max(axis=(1, 2))) + 1)[:, None]
        rho = -np.einsum("p,tpz->tz", w, stieltjes(x + 0.01j, w, sig, tol=1e-10, max_iter=3000).imag) / np.pi
        return np.where(rho > 1e-3, x, -np.inf).max(axis=1)
    lo, hi = np.zeros(len(sig)), 2 * np.sqrt((sig * w).sum(axis=2).max(axis=1)) + 1e-3  # hi: always outside
    for _ in range(steps):
        x = (lo + hi) / 2
        out = _walk(x, w, sig, steps=40)[1]
        lo, hi = np.where(out, lo, x), np.where(out, x, hi)
    return hi


def phi_psi_chi(z, t, w, mu, s, gamma, paper=False):
    """phi = v'R v, psi = v'R w_t, chi = w_t'R w_t at real z > L+(t) (Eq. 21). z: (T,) -> three (T,) arrays."""
    sig = variance_profile(t, mu, s, gamma, paper)
    if paper:  # published numerics: plain fixed point at z + 1e-6 i (z may then lie inside the bulk)
        m = stieltjes(np.asarray(z, float)[:, None] + 1e-6j, w, sig, tol=1e-12, max_iter=3000)[:, :, 0].real
    else:
        m, _ = _walk(np.asarray(z, float), w, sig, steps=40)
    f = 1 - np.exp(-np.atleast_1d(t)[:, None] * mu)
    return (m * w).sum(1), (m * w * f).sum(1), (m * w * f ** 2).sum(1)


def F(theta, z, t, w, mu, s, gamma, paper=False):
    """Outlier function (Eq. 22): an outlier sits at z where F = 0; F < 0 at z = L+ iff an outlier exists."""
    phi, psi, chi = phi_psi_chi(z, t, w, mu, s, gamma, paper)
    return (1 - theta * psi) ** 2 - theta ** 2 * phi * chi


def theta_c(t, w, mu, s, gamma, delta=1e-6, paper=False):
    """BBP threshold theta_c(t) = 1 / (psi + sqrt(phi chi)) at L+(t) + delta (Eq. 16). Returns (theta_c, L+)."""
    L = upper_edge(t, w, mu, s, gamma, paper=paper)
    phi, psi, chi = phi_psi_chi(L + delta, t, w, mu, s, gamma, paper)
    return 1 / (psi + np.sqrt(np.clip(phi * chi, 0, None))), L


def outlier(theta, t, w, mu, s, gamma, delta=1e-6, iters=50, paper=False):
    """Outlier location xi_t and teacher overlap q_t = phi / F'(xi) (residue of v'(z - S)^-1 v), NaN when absent."""
    t = np.atleast_1d(t)
    tc, L = theta_c(t, w, mu, s, gamma, delta, paper)
    lo, hi = L + delta, L + delta + 2 * theta + 10
    for _ in range(iters):  # bisection on F(z) = 0, F < 0 at lo and > 0 at hi
        mid = (lo + hi) / 2
        neg = F(theta, mid, t, w, mu, s, gamma, paper) < 0
        lo, hi = np.where(neg, mid, lo), np.where(neg, hi, mid)
    xi = (lo + hi) / 2
    h = 1e-4 * (1 + abs(xi))
    dF = (F(theta, xi + h, t, w, mu, s, gamma, paper) - F(theta, xi - h, t, w, mu, s, gamma, paper)) / (2 * h)
    phi = phi_psi_chi(xi, t, w, mu, s, gamma, paper)[0]
    out = theta > tc
    return np.where(out, xi, np.nan), np.where(out, phi / dF, np.nan)
