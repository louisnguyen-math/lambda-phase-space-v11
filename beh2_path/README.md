# BeH2 at the intersection on the insertion path (v11: Sec. V B, Fig. 6, Table II)

Path: Purvis et al., Int. J. Quantum Chem. 23, 835 (1983); Duston et al. (2025), Eq. 20:
Be (0,0,0); H (x, +-(2.540 - 0.46x), 0) in bohr. (Bian et al. 2026 quote the same path in Angstrom: 1.344 A = 2.540 a0.)
CAS(4,12)/6-31G**, Be 1s frozen, Gamma' only, Be clamped, M_q = 2 m_H. Run from this folder (needs PySCF; fci_check.py also uses ../beh2).

| Step | Command | Output |
|---|---|---|
| Path scan by C2v irrep | `python path_bohr.py 2.3 3.1 0.1` | printed gaps |
| Exact A1/B2 crossings | `python cross.py` | x_c = 2.54150, 2.93393 a0 |
| zeta against offset | `python zeta_new.py 0.1 0.03 0.01 0.006 0.004 0.003 0.002 0.001 -0.002` | `zeta_new_0.1.npy` |
| Lambda maps | `python map_new.py 0.002` (also 0.004 0.006 0.008 0.010; step check `0.002 0.0002`) | `Lmap_ds*.npy`, `map_*.log` |
| Reversed offset | `python rev.py` | Lambda = -12.15 at ds = -0.002 |
| FCI validation | `python fci_check.py` | gaps within 0.02-0.13 eV |
| Figure | `python fig_beh2.py` | `../figures/output/Fig_beh2.png/.pdf` |

The v9 seam point H (2.0214, +-1.0185, 0) a0 in ../beh2 remains valid as a second point on the same seam (y* = 0.0047 a0).
