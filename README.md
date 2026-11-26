<div align="center">

# Random Matrix Theory of Early-Stopped Gradient Flow
### A Transient BBP Scenario

**Florentin Coeurdoux · Grégoire Ferré · Jean-Philippe Bouchaud**

*NeurIPS 2026*

[![arXiv](https://img.shields.io/badge/arXiv-2604.18450-b31b1b.svg)](https://arxiv.org/abs/2604.18450)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open the quickstart](https://img.shields.io/badge/notebook-quickstart-orange.svg)](notebooks/quickstart.ipynb)

</div>

<p align="center">
  <img src="assets/fig1_bulk.png" alt="Spectrum of S_t during training: the teacher outlier (red line) separates from the bulk, then is swallowed again" width="90%">
</p>

<p align="center"><em>
Spectrum of the learned matrix during training (N = 500, θ = 6). Histograms: simulation; black curves: our Dyson-equation theory.
The <b>red line</b> is the teacher outlier: it <b>pops out</b> of the bulk around t ≈ 1, then the bulk grows and <b>swallows it back</b> by t ≈ 330.
</em></p>

## 💡 The idea in one paragraph

We train a linear student on a teacher-student regression task with gradient flow, and watch the eigenvalues of
$S_t = A_t + A_t^\top$. The signal shows up as a single **outlier** eigenvalue (a BBP transition). With anisotropic
input covariance, the outlier is only **transient**: it appears, then gets **reabsorbed** into the bulk as
the bulk keeps spreading during training. The detection threshold $\theta_c(t)$ is therefore
**not monotone in time**, and its minimum gives a clean spectral picture of **early stopping**: stop while the outlier is out.

## 🚀 Quickstart

```bash
git clone https://github.com/FlorentinCDX/rmt-early-stopping.git
cd rmt-early-stopping
pip install -r requirements.txt
```

Then pick what you need:

| I want to... | Run | Time |
|---|---|---|
| see theory vs. simulation | `jupyter notebook notebooks/quickstart.ipynb` | ~1 min, CPU |
| check the theory | `python -m pytest -q` | seconds |
| rebuild one figure | `PYTHONPATH=. python figures/fig2_theta_c.py` | see below |
| rebuild every figure of the paper | `./make_all.sh` (outputs to `out/`) | ~1 h, GPU for Figs. 6-7 |

## 📊 Reproducing the figures

Each script in `figures/` makes one figure and can be run on its own.

| Script | Paper | What it shows |
|---|---|---|
| `fig1_bulk.py` | Fig. 1 | bulk spectrum and outlier: simulation vs. Dyson equation (above) |
| `fig2_theta_c.py` | Fig. 2 | detection threshold $\theta_c(t)$ |
| `fig3_phase_theta_t.py` | Fig. 3 | $(\theta, t)$ phase diagram with $t_1$, $t_2$, $t_{\rm opt}$ |
| `fig4_phase_maps.py` | Fig. 4 | regime maps in the $(\theta, \lambda_-)$ and $(\theta, \gamma)$ planes |
| `fig5_powerlaw.py` | Fig. 5 | teacher overlap for a power-law spectrum |
| `fig_nonlinear_bulk.py` | Figs. 6-7 | spectra of a 2-layer MLP and of 1-layer self-attention (GPU recommended) |
| `outlier_pairs.py` | App. G | the numbers on why outliers come in pairs |

<details>
<summary><b>Two numerical versions of Figs. 1-3</b></summary>

By default the theory uses the exact bulk edge and a GOE initialisation, as stated in the paper. Figs. 1-3 also have a
`*_paper.pdf` version (`paper=True`), which reproduces the numerics behind the published figures: a Gaussian i.i.d.
initialisation and a bulk edge read off a smoothed density. This shifts $\theta_c$ at early times but changes no conclusion.

</details>

## 🗂️ What's in the box

```
rmt_es/
├── theory.py     # N → ∞ theory: Dyson equation, bulk edge, θ_c, outlier and overlap
├── simulate.py   # finite-N gradient flow
├── nets.py       # MLP and self-attention in PyTorch
└── style.py      # figure style
figures/          # one script per paper figure
notebooks/        # quickstart notebook
tests/            # checks of the theory
```

## 📝 Citation

If this code or paper is useful to you, please cite:

```bibtex
@inproceedings{coeurdoux2026rmt,
  title     = {Random Matrix Theory of Early-Stopped Gradient Flow: A Transient {BBP} Scenario},
  author    = {Coeurdoux, Florentin and Ferr{\'e}, Gr{\'e}goire and Bouchaud, Jean-Philippe},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

Questions or issues? Feel free to [open an issue](https://github.com/FlorentinCDX/rmt-early-stopping/issues).
Released under the [MIT license](LICENSE).
