"""Fig. 5: teacher overlap of the top eigenvector for a power-law spectrum p(lambda) ~ lambda^-1.5 on [0.1, 5].

Three signals, drawn like Fig. 2 to sit next to the text: weak and strong transient, persistent. (A never-detected
signal is not shown: its q_t ~ 1/N is invisible on a linear axis.)
"""
import numpy as np
from rmt_es import simulate as sim, style
import matplotlib.pyplot as plt

N, SEEDS = 400, 30
CURVES = [(2.0, ":"), (3.0, "-"), (10.0, "--")]  # weak transient, strong transient, stays out
T = np.logspace(np.log10(0.05), 3, 85)

rng = np.random.default_rng(0)
style.use(font=7.13, label=1.14)
fig, ax = plt.subplots(figsize=(2.45, 2.4))
for theta, ls in CURVES:
    q = np.mean([sim.top_overlap(*sim.flow(sim.power_law_mu(N, rng), theta, T, rng))[1] for _ in range(SEEDS)], axis=0)
    ax.plot(T, q, "k" + ls, lw=1.02, label=rf"$\theta = {theta:g}$")
ax.set(xscale="log", xlim=(0.05, 1000), ylim=(0, 1), xlabel=r"Training time  $t$", ylabel=r"$q_t = (u_t^\star \cdot v)^2$")
ax.grid(True, which="both", alpha=0.3)
ax.legend(loc="center right", fontsize=6.62)
style.save(fig, "fig5_powerlaw")
