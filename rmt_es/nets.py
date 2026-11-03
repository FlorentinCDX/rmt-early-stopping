"""Nonlinear models trained by full-batch GD (Euler steps of gradient flow, t = step * lr), batched over realisations.

Same data as the linear model: X = U diag(sqrt(mu)) V' (N x M), Y = theta v v' X + Z, Z ~ N(0, 1/M), GOE init.
We track the top eigenvector of W + W' of each square N x N weight and its overlap with the teacher v.
"""
import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def data(B, N, M, mu, theta, seed):
    """B realisations of (X, Y, v) as torch tensors (B,N,M), (B,N,M), (B,N)."""
    g = torch.Generator().manual_seed(seed)
    randn = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    U = torch.linalg.qr(randn(B, N, N))[0]
    V = torch.linalg.qr(randn(B, M, N))[0]                       # orthonormal columns (M >= N)
    X = U * torch.as_tensor(np.sqrt(mu)) @ V.transpose(1, 2)
    v = randn(B, N)
    v /= v.norm(dim=1, keepdim=True)
    Y = torch.as_tensor(theta).reshape(-1, 1, 1) * v[:, :, None] * (v[:, None, :] @ X) + randn(B, N, M) / np.sqrt(M)
    return X.float().to(DEV), Y.float().to(DEV), v.float().to(DEV)


def goe(B, N, g):
    G = torch.randn(B, N, N, generator=g)
    return ((G + G.transpose(1, 2)) / np.sqrt(2 * N)).to(DEV)


def spectrum(W, v):
    """Eigenvalues (B, N) of S = W + W' and the top-eigenvector overlap (u_top . v)^2 (B,), per realisation."""
    e, U = torch.linalg.eigh(W + W.transpose(1, 2))
    return e.cpu().numpy(), ((U[:, :, -1] * v).sum(1) ** 2).cpu().numpy()


def train(model, X, Y, v, lr, times, seed=0, spectra=False):
    """Train `model` ('mlp' or 'attention'); returns {weight name: overlaps (B, len(times))},
    and with spectra=True also {weight name: eigenvalues (B, len(times), N)}."""
    g = torch.Generator().manual_seed(seed)
    B, N, M = X.shape
    names = ("W1", "W2") if model == "mlp" else ("W_Q", "W_K", "W_V")
    W = {n: goe(B, N, g).requires_grad_() for n in names}
    if model == "mlp":
        forward = lambda: W["W2"] @ torch.tanh(W["W1"] @ X)
    else:
        with torch.no_grad():  # attention temperature: scores start with std 0.5 (1/sqrt(N) leaves softmax uniform here)
            scale = 0.5 / ((W["W_K"] @ X).transpose(1, 2) @ (W["W_Q"] @ X)).std()
        forward = lambda: (W["W_V"] @ X) @ torch.softmax((W["W_K"] @ X).transpose(1, 2) @ (W["W_Q"] @ X) * scale, dim=1)
    steps = np.round(np.asarray(times) / lr).astype(int)
    out, eigs = {n: [] for n in names}, {n: [] for n in names}
    for k in range(steps.max() + 1):
        if k in steps:
            with torch.no_grad():
                for n in names:
                    e, q = spectrum(W[n], v)
                    out[n].append(q), eigs[n].append(e)
        loss = 0.5 * ((forward() - Y) ** 2).sum()
        grads = torch.autograd.grad(loss, list(W.values()))
        with torch.no_grad():
            for w, gr in zip(W.values(), grads):
                w -= lr * gr
    q = {n: np.stack(x, axis=1) for n, x in out.items()}
    return (q, {n: np.stack(x, axis=1) for n, x in eigs.items()}) if spectra else q
