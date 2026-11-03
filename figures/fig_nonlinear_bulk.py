"""Fig. 1 for the nonlinear models: spectrum of W + W' for every square weight (one row each) at 6 times, theta = 15,
30 realisations. No closed-form theory here: the dark line is
the smoothed envelope of the histogram, and the red line marks the mean top eigenvalue when it is an outlier, i.e. above
the theta = 0 top eigenvalue by more than max(4 std, 0.15) over realisations (the rule of the rebuttal code)."""
import colorsys
import os
import sys
import numpy as np
from rmt_es import nets, simulate as sim, style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

N, SEEDS, THETA = 500, 30, 15.0
RUNS = {"mlp": dict(lr=0.015, T=[0.1, 0.5, 2, 7, 20, 200], seed=3),
        "attention": dict(lr=0.01, T=[0.5, 2, 5, 10, 50, 300], seed=3)}
LABEL = {"W1": "$W_1$", "W2": "$W_2$", "W_Q": "$W_Q$", "W_K": "$W_K$", "W_V": "$W_V$"}
COLOR = {"W1": style.NEVER, "W2": style.STAYS, "W_Q": style.NEVER, "W_K": style.STAYS, "W_V": style.INOUT}  # paper's pastel trio
DARK = {n: colorsys.hls_to_rgb(*(lambda h, l, s: (h, 0.35, s))(*colorsys.rgb_to_hls(*plt.matplotlib.colors.to_rgb(c)))) for n, c in COLOR.items()}


def kde(x, e, h):
    """Adaptive Gaussian KDE (Abramson): bandwidth h * sqrt(g / pilot), narrow in peaks (W_V spike), wide in tails."""
    gauss = lambda h_: np.exp(-0.5 * ((x[:, None] - e) / h_) ** 2) / (h_ * np.sqrt(2 * np.pi))
    pilot = np.interp(e, x, gauss(h).mean(1))
    return gauss(np.clip(h * np.sqrt(np.exp(np.log(pilot).mean()) / pilot), h / 5, 3 * h)).mean(1)


for model in sys.argv[1:] or RUNS:
    lr, T, seed = RUNS[model]["lr"], np.array(RUNS[model]["T"]), RUNS[model]["seed"]
    f = f"out/fig_{model}_bulk.npz"
    if not os.path.exists(f):
        res = {}
        for tag, theta, s in (("signal", THETA, seed), ("null", 0.0, 1000)):
            X, Y, v = nets.data(SEEDS, N, N, sim.two_block_mu(N), np.full(SEEDS, theta), seed=s)
            q, e = nets.train(model, X, Y, v, lr, T, seed=100 + s, spectra=True)
            res |= {f"{tag}|{n}|q": q[n] for n in q} | {f"{tag}|{n}|e": e[n] for n in e}
        np.savez(f, **res)
    d = np.load(f)
    names = [n for n in LABEL if f"signal|{n}|e" in d.files]

    style.use(font=6.8, serif=True, label=1.1)
    fig, axes = plt.subplots(len(names), len(T), figsize=(5.5, 0.6 + 1.2 * len(names)), squeeze=False)
    for r, n in enumerate(names):
        e, e0, q = d[f"signal|{n}|e"], d[f"null|{n}|e"], d[f"signal|{n}|q"]
        top, top0, bot, bot0 = e[:, :, -1], e0[:, :, -1], e[:, :, 0], e0[:, :, 0]
        out = top.mean(0) > top0.mean(0) + np.maximum(4 * top0.std(0), 0.15)
        out_lo = bot.mean(0) < bot0.mean(0) - np.maximum(4 * bot0.std(0), 0.15)  # W a v' + v a' has eigenvalues +-|a||v|: two outliers
        print(model, n, "outlier at t =", T[out], "| negative outlier at t =", T[out_lo], "| mean top", top.mean(0).round(2), "| theta=0 top", top0.mean(0).round(2), "| q", q.mean(0).round(3))
        for c, ax in enumerate(axes[r]):
            lo, hi = min(bot[:, c].mean(), np.sort(e[:, c].ravel())[SEEDS], e0[:, c].min()), max(top[:, c].mean(), np.sort(e[:, c].ravel())[-SEEDS - 1], e0[:, c].max())
            bins = np.linspace(lo - 0.13 * (hi - lo), hi + 0.13 * (hi - lo), 100)
            ax.hist(e[:, c].ravel(), bins=bins, density=True, color=COLOR[n])
            x = np.linspace(bins[0], bins[-1], 800)
            bulk = e[:, c, int(out_lo[c]):N - int(out[c])]  # outliers are not part of the envelope
            y = kde(x, bulk.ravel(), 2.2 * (bins[1] - bins[0]))
            y[(x < np.quantile(bulk.min(1), 0.5)) | (x > np.quantile(bulk.max(1), 0.5))] = np.nan  # stop at the bulk edge, before the outliers
            ax.plot(x, y, color=DARK[n], lw=0.81)
            ax.axvline(0, color="gray", ls="--", lw=0.41)
            for o, ev in ((out[c], top), (out_lo[c], bot)):
                if o:
                    ax.axvline(ev[:, c].mean(), color=style.OUTLIER, lw=1.02)
            ax.set_xlim(bins[0], bins[-1])
            ax.xaxis.set_major_locator(plt.MaxNLocator(3, integer=True))  # avoids crowded '-2.5 0.0 2.5' ticks
            ax.grid(alpha=0.3, lw=0.34)
            ax.set_yticklabels([])
            if r == 0:
                ax.set_title(f"$t = {T[c]:g}$", pad=2)
            if r == len(names) - 1:
                ax.set_xlabel(r"$\lambda$", labelpad=1)
        axes[r, 0].set_ylabel(LABEL[n], rotation=0, labelpad=9, va="center")
    handles = [Patch(color=COLOR[n], label=rf"{LABEL[n]}, $\theta = {THETA:g}$") for n in names] + [Line2D([], [], color=style.OUTLIER, lw=1.02, label="outliers (mean extreme eigenvalues)")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=6.1, frameon=False)
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.3, rect=(0, 0.25 / (0.6 + 1.2 * len(names)), 1, 1))
    style.save(fig, f"fig_{model}_bulk")
