"""Fig. 3: (theta, t) phase diagram for lam_- = 0.1, gamma = 1, alpha = 0.5, with t1, t2 and t_opt."""
import sys
import numpy as np
from rmt_es import style, theory as th
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

blocks = th.two_block(lam_minus=0.1)
t = np.logspace(np.log10(0.05), np.log10(3000), 400)
theta = np.logspace(np.log10(0.9), np.log10(105), 500)
for paper in [m == "paper" for m in sys.argv[1:] or ("exact", "paper")]:
    # shortcut: the published Fig. 3 phase map used t <= ~82 only (flat t2 = theta_c(82) = 5 beyond); t_opt used all t
    t_scan = t[t <= 82] if paper else t
    tc = th.theta_c(t_scan, *blocks, 1.0, paper=paper)[0]
    tc = np.concatenate([tc, np.full(len(t) - len(t_scan), tc[-1])])
    out = theta[:, None] > tc[None, :]
    state = np.where(out, 1, np.where(np.maximum.accumulate(out, axis=1), 2, 0))  # 0 never yet, 1 out, 2 reabsorbed
    k = np.argmin(tc)
    # t_opt: argmax over t of the theory overlap q_t (residue formula), on a theta grid above min theta_c
    th_opt = np.logspace(np.log10(tc[k] * 1.0005), np.log10(40), 22)
    t_opt = [t[np.nanargmax(np.nan_to_num(th.outlier(x, t, *blocks, 1.0, paper=paper)[1], nan=-1))] for x in th_opt]

    style.use(font=7.9)
    fig, ax = plt.subplots(figsize=(4.75, 3.15))
    ax.pcolormesh(t, theta, state, cmap=ListedColormap([style.NEVER, style.STAYS, style.INOUT]), vmin=0, vmax=2, alpha=0.7, shading="auto", rasterized=True)
    ax.plot(t[: k + 1], tc[: k + 1], "k-", label=r"$t_1(\theta)$")
    rise = np.r_[True, np.diff(tc[k:]) >= 0]
    ax.plot(t[k:][rise], tc[k:][rise], "k--", label=r"$t_2(\theta)$")
    ax.plot(t_opt, th_opt, "r.-", ms=4, label=r"$t_{\rm opt}(\theta)$")
    ax.set(xscale="log", yscale="log", xlim=(0.05, 3000), ylim=(0.9, 105), xlabel=r"Training time  $t$", ylabel=r"Signal strength  $\theta$")
    ax.grid(True, which="both", alpha=0.3)
    patches = [Patch(color=c, alpha=0.7, label=l) for c, l in ((style.NEVER, "Never out"), (style.STAYS, "Stays out"), (style.INOUT, "In-and-out"))]
    ax.legend(handles=patches + ax.get_lines(), loc="upper right")
    style.save(fig, "fig3_phase_theta_t" + "_paper" * paper)
    print("paper" if paper else "exact", "min theta_c", tc[k].round(3), "at t", t[k].round(2), "theta_c(end)", tc[-1].round(3))
