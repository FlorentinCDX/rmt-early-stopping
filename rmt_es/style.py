"""Matplotlib style of the paper figures (sizes are final print sizes, so include them at natural width)."""
import os
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NEVER, STAYS, INOUT = "#AED6F1", "#A9DFBF", "#FAD7A0"   # Figs 3-4 region colours
HIST, OUTLIER = "#AED6F1", "tomato"                      # Fig 1


def use(font=7.9, serif=False, label=1.2):
    plt.rcParams.update({
        "font.size": font, "axes.labelsize": label * font, "legend.fontsize": 0.85 * font,
        "font.family": "serif" if serif else "sans-serif", "mathtext.fontset": "cm" if serif else "dejavusans",
        "axes.linewidth": 0.42, "xtick.major.width": 0.42, "ytick.major.width": 0.42,
        "xtick.minor.width": 0.42, "ytick.minor.width": 0.42, "lines.linewidth": 1.05,
        "grid.linewidth": 0.42, "grid.alpha": 0.5, "legend.framealpha": 0.9,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })


def save(fig, name):
    os.makedirs("out", exist_ok=True)
    fig.savefig(f"out/{name}.pdf", metadata={"CreationDate": None})  # no timestamp: re-renders give no git diff
    fig.savefig(f"out/{name}.png", dpi=200)
    plt.close(fig)


def phase_map(ax, theta, y, tc1, tc2, alpha=0.85):
    """Fig.-4-style regime map over (theta, y): never out below tc1(y), stays out above tc2(y), in-and-out between."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    tc2 = np.maximum(tc2, tc1)
    state = np.where(theta[None, :] < tc1[:, None], 0, np.where(theta[None, :] > tc2[:, None], 1, 2))
    ax.pcolormesh(theta, y, state, cmap=ListedColormap([NEVER, STAYS, INOUT]), vmin=0, vmax=2, alpha=alpha, shading="auto", rasterized=True)
    ax.plot(tc1, y, "k-", label=r"$\theta_{c,1}$")
    wedge = tc2 > tc1 * 1.001
    ax.plot(np.where(wedge, tc2, np.nan), y, "k--", label=r"$\theta_{c,2}$")
    ax.set(xscale="log", yscale="log", xlim=(theta[0], theta[-1]), ylim=(y[0], y[-1]))
    ax.grid(True, which="both", alpha=0.3)
    patches = [Patch(color=c, alpha=alpha, label=l) for c, l in ((NEVER, "Never out"), (STAYS, "Stays out"), (INOUT, "In-and-out"))]
    return patches + ax.get_lines()
