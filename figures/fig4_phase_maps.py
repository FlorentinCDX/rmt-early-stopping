"""Fig. 4: regime maps (a) in the (theta, lam_-) plane at gamma = 1 and (b) in the (theta, gamma) plane at lam_- = 0.1,
from theta_c(t) over t in [0.05, 3000]: never out below min_t theta_c, stays out above theta_c(3000), in-and-out between.
gamma < 1 adds the frozen null-space block of App. B (3 x 3 Dyson system)."""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from rmt_es import style, theory as th
import matplotlib.pyplot as plt

T = np.logspace(np.log10(0.05), np.log10(3000), 150)
LAM, GAMMA = np.logspace(-2, 0, 60), np.logspace(-2, np.log10(2), 50)


def thresholds(args):
    lam, gamma = args
    tc = th.theta_c(T, *th.two_block(lam_minus=lam, gamma=gamma), gamma)[0]
    return tc.min(), tc[-1]


if __name__ == "__main__":
    f = "out/fig4_phase_maps.npz"
    if not os.path.exists(f):
        with ProcessPoolExecutor() as ex:
            np.savez(f, lam=list(ex.map(thresholds, [(l, 1.0) for l in LAM])), gamma=list(ex.map(thresholds, [(0.1, g) for g in GAMMA])))
    d = np.load(f)
    style.use(font=7.9)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.45))
    for ax, (tc1, tc2), y, theta, ylabel in (
            (axes[0], d["lam"].T, LAM, np.logspace(-1, np.log10(30), 600), r"Covariance anisotropy  $\lambda_-$"),
            (axes[1], d["gamma"].T, GAMMA, np.logspace(0, 3, 600), r"Sample ratio  $\gamma = M/N$")):
        handles = style.phase_map(ax, theta, y, tc1, tc2)
        ax.set(xlabel=r"Signal strength  $\theta$", ylabel=ylabel)
    axes[1].axhline(1, color="gray", ls=":", lw=0.8)
    for ax, tag in zip(axes, "ab"):
        ax.set_title(f"({tag})", loc="left", fontsize=7.9, pad=3)
    handles[3].set_label(r"$\theta_{c,1} = \min_t \theta_c(t)$"), handles[4].set_label(r"$\theta_{c,2} = \theta_c(\infty)$")
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0.09, 1, 1))
    style.save(fig, "fig4_phase_maps")
