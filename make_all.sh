#!/usr/bin/env bash
# Rebuild every figure of the paper into out/. Times measured on 30 CPU cores + one NVIDIA A10 GPU.
set -e
export PYTHONPATH=. OMP_NUM_THREADS=1
python figures/fig1_bulk.py             # ~20 s     Fig. 1
python figures/fig2_theta_c.py          # ~1.5 min  Fig. 2
python figures/fig3_phase_theta_t.py    # ~15 min   Fig. 3
python figures/fig4_phase_maps.py       # ~10 min   Fig. 4
python figures/fig5_powerlaw.py         # ~5 min    Fig. 5
python figures/fig_nonlinear_bulk.py    # ~25 min on GPU  Figs. 6-7 (App. G)
python figures/outlier_pairs.py         # ~30 s on GPU    numbers of App. G (prints, no figure)
