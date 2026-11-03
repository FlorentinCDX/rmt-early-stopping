"""Fig. 1: bulk spectrum of S_t, simulation (20 realisations, N=500) vs 2x2 Dyson density, with the theta=6 outlier."""
import numpy as np
from rmt_es import simulate as sim, style, theory as th
import matplotlib.pyplot as plt

N, THETA, SEEDS = 500, 6.0, 20
T = np.array([0.1, 0.246, 1.49, 3.66, 22.2, 54.6, 330, 2000])
blocks = th.two_block(alpha=0.5, lam_minus=0.1, gamma=1.0)
mu = sim.two_block_mu(N)

for paper in (False, True):
    rng = np.random.default_rng(0)
    eigs = np.concatenate([np.linalg.eigvalsh(sim.flow(mu, THETA, T, rng, paper=paper)[0]) for _ in range(SEEDS)], axis=1)
    xi, _ = th.outlier(THETA, T, *blocks, 1.0, paper=paper)

    style.use(font=6.8, serif=True, label=1.1)
    fig, axes = plt.subplots(2, 4, figsize=(5.5, 2.75))
    for i, (ax, t, e, x_out) in enumerate(zip(axes.flat, T, eigs, xi)):
        lo, hi = e.min(), np.nanmax([np.sort(e)[-SEEDS - 1], x_out])
        x = np.linspace(lo - 0.13 * (hi - lo), hi + 0.13 * (hi - lo), 800)
        ax.hist(e, bins=x[::8], density=True, color=style.HIST, label="Simu")
        ax.plot(x, th.density(x, np.array([t]), *blocks, 1.0, eta=1e-2 if paper else 1e-3, paper=paper)[0], "k", lw=0.81, label="Theo")
        ax.axvline(0, color="gray", ls="--", lw=0.41)
        if not np.isnan(x_out):
            ax.axvline(x_out, color=style.OUTLIER, lw=1.02)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(bottom=0)
        ax.set_title(f"$t = {t:.3g}$", pad=2)
        ax.grid(alpha=0.3, lw=0.34)
        if i % 4:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Density")
        if i >= 4:
            ax.set_xlabel(r"$\lambda$", labelpad=1)
    axes[1, 3].legend(loc="upper right", fontsize=6.1, frameon=False)
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.3)
    style.save(fig, "fig1_bulk" + "_paper" * paper)
