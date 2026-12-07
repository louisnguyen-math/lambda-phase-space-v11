# BeH2 near-seam slice (Sec. V B, Fig. 9, Table III)

Run from this folder (needs PySCF). Times are for 2 CPU cores.

| Step | Command | Output | Time |
|---|---|---|---|
| Full valence CI along the published path (validation) | `python beh2.py` | printed gaps | ~6 min |
| CAS(4,12) path scan: gap, Gamma', derivative couplings | `python beh2_scan.py 1.8 2.6 0.05` | `scan_1.8_2.6.npy` | ~1 min |
| Seam search (3-parameter gap minimization) | `python seam2.py` | `seam.npy` | ~8 min |
| zeta against offset from the seam | `python beh2_slice.py` | printed table (Fig. 9a) | ~1 min |
| zeta in the moving and fixed frames at 11 offsets | `python zeta_more.py` | `zeta_more.npy` (Fig. 9a) | ~15 min |
| Lambda maps, 2/3/4 states, both frames | `python beh2_map.py 0.002` and `python beh2_map.py 0.004` (step check: `python beh2_map.py 0.002 0.0002`); extra offsets for Fig. 9a,d: `python beh2_map.py 0.003`, `0.006`, `0.008` | `Lmap_ds*.npy`, `map*.log` | ~2 min each alone, ~25 min each when run in parallel |
| Figure | `python fig_beh2.py` (also run by `run_all.sh`) | `../figures/output/Fig_beh2.png/.pdf` | seconds |

Conventions: units bohr and hartree; Be clamped; slice coordinate q = displacement of both H atoms along -y; M_q = 2 m_H; translation coupling Gamma' of Tao et al. (2024) only (Gamma'' not included); scan path of Bian et al. (arXiv:2506.15994, Eq. 60), with units assumed to be bohr.
