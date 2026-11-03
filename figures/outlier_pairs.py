"""App. G, 'Why the outliers come in pairs' (prints numbers, no figure). theta = 15, 30 realisations.

For each weight, the learned part dW = W_t - W_0 is ~ rank one, s a r': we print how its read side r and write side a
align with the teacher v. Then the check: with W_2(0) = I, W_1 learns a symmetric v v' and its negative outlier vanishes.
"""
import numpy as np
import torch
from rmt_es import nets, simulate as sim

B, N = 30, 500
X, Y, v = nets.data(B, N, N, sim.two_block_mu(N), np.full(B, 15.0), seed=3)


def run(model, lr, t, w2_identity=False):
    g = torch.Generator().manual_seed(103)
    names = ("W1", "W2") if model == "mlp" else ("W_Q", "W_K", "W_V")
    W = {n: nets.goe(B, N, g) for n in names}
    if w2_identity:
        W["W2"] = torch.eye(N, device=nets.DEV).repeat(B, 1, 1)
    W0 = {n: w.clone() for n, w in W.items()}
    for w in W.values():
        w.requires_grad_()
    if model == "mlp":
        fwd = lambda: W["W2"] @ torch.tanh(W["W1"] @ X)
    else:
        with torch.no_grad():  # same temperature as nets.train
            scale = 0.5 / ((W["W_K"] @ X).transpose(1, 2) @ (W["W_Q"] @ X)).std()
        fwd = lambda: (W["W_V"] @ X) @ torch.softmax((W["W_K"] @ X).transpose(1, 2) @ (W["W_Q"] @ X) * scale, dim=1)
    for _ in range(int(round(t / lr))):
        grads = torch.autograd.grad(0.5 * ((fwd() - Y) ** 2).sum(), list(W.values()))
        with torch.no_grad():
            for w, gr in zip(W.values(), grads):
                w -= lr * gr
    print(f"{model}, t = {t}" + (", W2(0) = I" if w2_identity else "") + f"   (random level |x.v| ~ {N ** -0.5:.3f})")
    with torch.no_grad():
        for n in names:
            U, _, Vh = torch.linalg.svd(W[n] - W0[n])
            e, Ue = torch.linalg.eigh(W[n] + W[n].transpose(1, 2))
            mean = lambda x: x.mean().item()
            print(f"  {n}: |read.v| = {mean((Vh[:, 0] * v).sum(1).abs()):.2f}  |write.v| = {mean((U[:, :, 0] * v).sum(1).abs()):.2f}"
                  f"  | eigenvalues of W+W': top {mean(e[:, -1]):.2f}, bottom {mean(e[:, 0]):.2f}"
                  f"  | (u_top.v)^2 = {mean((Ue[:, :, -1] * v).sum(1) ** 2):.2f}, (u_bottom.v)^2 = {mean((Ue[:, :, 0] * v).sum(1) ** 2):.2f}")


run("mlp", 0.015, 7)
run("attention", 0.01, 10)
run("mlp", 0.015, 7, w2_identity=True)
