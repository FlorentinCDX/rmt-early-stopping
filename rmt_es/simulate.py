"""Finite-N simulation of the closed-form gradient flow, written directly in the eigenbasis of XX^T (Eq. 7).

Only the eigenvalues mu of XX^T matter: in that basis A_LS = theta v v' + Gamma diag(mu^-1/2), with Gamma
i.i.d. N(0, 1/M) on the M non-null directions, and A_init is GOE (rotation invariant).
"""
import numpy as np


def two_block_mu(N, alpha=0.5, lam_minus=0.1, gamma=1.0):
    """XX^T eigenvalues: alpha*min(N,M) at 1, the rest of the M non-zero ones at lam_minus^2, then N - M zeros."""
    r = min(N, int(round(gamma * N)))
    n_fast = int(round(alpha * r))
    return np.concatenate([np.ones(n_fast), np.full(r - n_fast, lam_minus ** 2), np.zeros(N - r)])


def power_law_mu(N, rng, beta=1.5, lam_min=0.1, lam_max=5.0):
    from .theory import inverse_cdf
    return inverse_cdf(rng.random(N), beta, lam_min, lam_max) ** 2


def goe(N, rng):
    G = rng.standard_normal((N, N))
    return (G + G.T) / np.sqrt(2 * N)


def flow(mu, theta, times, rng, gamma=1.0, paper=False):
    """S_t = A_t + A_t' at each time (stacked, shape (T, N, N)) and the teacher v.

    paper: i.i.d. N(0, 1/N) A_init (what the published figures used) instead of GOE.
    """
    N = len(mu)
    v = rng.standard_normal(N)
    v /= np.linalg.norm(v)
    A0 = rng.standard_normal((N, N)) / np.sqrt(N) if paper else goe(N, rng)
    inv_sqrt = np.divide(1, np.sqrt(mu), out=np.zeros_like(mu), where=mu > 0)
    A_ls = theta * np.outer(v, v) + rng.standard_normal((N, N)) / np.sqrt(gamma * N) * inv_sqrt
    e = np.exp(-np.asarray(times)[:, None, None] * mu[None, None, :])  # right-multiplication by exp(-t XX')
    A = A0 * e + A_ls * (1 - e)
    return A + A.transpose(0, 2, 1), v


def top_overlap(S, v):
    """Top eigenvalue and (u_top . v)^2 for each S in a stack (T, N, N)."""
    lam, U = np.linalg.eigh(S)
    return lam[:, -1], (U[:, :, -1] @ v) ** 2
