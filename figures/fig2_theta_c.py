"""Fig. 2: BBP threshold theta_c(t) (Eq. 16) for alpha = 0.5, lam_- in {1, 0.1}."""
import numpy as np
from rmt_es import style, theory as th
import matplotlib.pyplot as plt

t = np.logspace(np.log10(0.02), np.log10(200), 150)
for paper in (False, True):
    style.use(font=7.13, label=1.14)
    fig, ax = plt.subplots(figsize=(2.45, 2.4))
    for lm, ls in ((1.0, "-"), (0.1, "--")):
        ax.plot(t, th.theta_c(t, *th.two_block(lam_minus=lm), 1.0, paper=paper)[0], "k" + ls, lw=1.02, label=rf"$\lambda_- = {lm:g}$")
    ax.set(xscale="log", xlim=(0.02, 200), ylim=(0.8 if paper else 0.4, 12), xlabel=r"Training time  $t$", ylabel=r"$\theta_c(t)$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right", fontsize=6.62)
    style.save(fig, "fig2_theta_c" + "_paper" * paper)
