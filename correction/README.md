# How large is the correction? (v11: Sec. IV B, Fig. 4)

Trapped phase-space crossing (`src/trapped_crossing.py`), exact diagonalization.

| Step | Command | Output |
|---|---|---|
| Error vs zeta at fixed hbar = 0.5 | `OUT=disc_gamma_hb0.5_main.npy python disc_gamma.py 0.5 0 0.1 0.25 0.5 1 2 4 6 8` and `OUT=disc_gamma_hb0.5_small.npy python disc_gamma.py 0.5 0.002 0.008 0.03` | `disc_gamma_hb0.5_main.npy`, `disc_gamma_hb0.5_small.npy` |
| Exact vs bare vs corrected densities (zeta = 0.5) | `python dens.py 4 1` and `python dens.py 4 2` | `dens_g4.0_b1.0.npz`, `dens_g4.0_b2.0.npz` |
| Figure | `python fig_correction.py` | `../figures/output/Fig_correction.png/.pdf` |

Upper-band thermal sum Z+, relative error against the exact band-resolved sum:
bare dX dP e^{-beta E} versus corrected Lambda e^{-beta(E+dE)}; at gamma = 0 both coincide.
