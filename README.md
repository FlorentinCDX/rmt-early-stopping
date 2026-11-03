# rmt-early-stopping

Code for the NeurIPS 2026 paper **Random Matrix Theory of Early-Stopped Gradient Flow: A Transient BBP Scenario**
(F. Coeurdoux, G. Ferré, J.-P. Bouchaud), [arXiv:2604.18450](https://arxiv.org/abs/2604.18450).

In linear teacher-student regression trained by gradient flow, the spectrum of $S_t = A_t + A_t^\top$ can develop a
teacher outlier that **appears and is later reabsorbed** into the bulk when the input covariance is anisotropic.
The detection threshold $\theta_c(t)$ is then not monotone in time, which gives a spectral picture of early stopping.

## Usage

```bash
pip install -r requirements.txt
jupyter notebook notebooks/quickstart.ipynb   # theory vs simulation in one minute on a CPU
./make_all.sh                                 # every figure of the paper into out/ (~1 h, GPU for Figs. 6-7)
python -m pytest -q                           # checks of the theory
```

Each script in `figures/` makes one figure and can be run on its own, e.g. `PYTHONPATH=. python figures/fig2_theta_c.py`.

| script | in the paper |
|---|---|
| `fig1_bulk.py` | Fig. 1, bulk spectrum and outlier: simulation vs Dyson equation |
| `fig2_theta_c.py` | Fig. 2, threshold $\theta_c(t)$ |
| `fig3_phase_theta_t.py` | Fig. 3, $(\theta, t)$ phase diagram with $t_1$, $t_2$, $t_{\rm opt}$ |
| `fig4_phase_maps.py` | Fig. 4, regime maps in the $(\theta, \lambda_-)$ and $(\theta, \gamma)$ planes |
| `fig5_powerlaw.py` | Fig. 5, teacher overlap for a power-law spectrum |
| `fig_nonlinear_bulk.py` | Figs. 6-7, spectra of a 2-layer MLP and of 1-layer self-attention (GPU recommended) |
| `outlier_pairs.py` | the numbers of App. G on why outliers come in pairs |

The code is in `rmt_es/`: `theory.py` ($N\to\infty$ theory: Dyson equation, bulk edge, $\theta_c$, outlier and overlap),
`simulate.py` (finite-$N$ gradient flow), `nets.py` (MLP and self-attention in PyTorch), `style.py` (figure style).

**Two numerical versions.** By default the theory uses the exact bulk edge and a GOE initialisation, as stated in the
paper. Figs. 1-3 also have a `*_paper.pdf` version (`paper=True`), which reproduces the numerics behind the published
figures: a Gaussian i.i.d. initialisation and a bulk edge read off a smoothed density. This shifts $\theta_c$ at early
times but changes no conclusion.

## Citation

```bibtex
@inproceedings{coeurdoux2026rmt,
  title     = {Random Matrix Theory of Early-Stopped Gradient Flow: A Transient {BBP} Scenario},
  author    = {Coeurdoux, Florentin and Ferr{\'e}, Gr{\'e}goire and Bouchaud, Jean-Philippe},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

MIT license.
