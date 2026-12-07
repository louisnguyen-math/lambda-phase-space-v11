# The hybrid Liouville volume on phase-space surfaces — code and data (version 11)

This repository contains every simulation, data file and plotting script behind the manuscript
**"The hybrid Liouville volume on phase-space surfaces"** (L. Nguyen, in preparation for *J. Chem. Phys.*), version 11.

It reproduces the six figures and two tables of the main text and the five figures and one table of the Supplementary Material. Every number quoted in the text can be regenerated from the scripts.

## Quick start

```bash
git clone https://github.com/louisnguyen-math/lambda-phase-space-v11.git
cd lambda-phase-space-v11
pip install -r requirements.txt
bash run_all.sh            # figures only, from the stored data (~30 s)
```

The figures are written to `figures/output/` as PNG (300 dpi) and vector PDF.

To recompute the data before plotting:

```bash
bash run_all.sh --recompute          # all model calculations (~15 min)
bash run_all.sh --recompute --lih    # also the PySCF LiH calculations (~30 min more)
```

The BeH₂ calculations (PySCF, CAS(4,12)) are run step by step from `beh2_path/`; see `beh2_path/README.md`.

## Repository layout

```
src/          reusable models (quantum torus, trapped crossing, conical intersection, LiH CI)
scripts/      numbered computations; each writes its results to data/
data/         stored results used by the figure scripts
correction/   Sec. IV B: exact vs bare vs corrected measure at a trapped crossing (Fig. 4)
beh2_path/    BeH2 at the intersection on the insertion path (Fig. 6, Table II)
beh2/         BeH2 at a second seam point (y* = 0.0047 a0)
figures/      plotting scripts; output/ holds the generated figures
zeta_tool.py  zeta(X) and the omitted-state sign test from tabulated gaps and couplings
run_all.sh    one-command rebuild
```

## Main text

| Paper item | Content | Data | Script |
|---|---|---|---|
| Fig. 1 | Λ surface at ζ = 3; Λ-positivity phase diagram with LiH isotopologues | `lih_table.npy` | `figures/make_figures_ab_initio.py` |
| Fig. 2 | Graph criterion, determinant reduction, γ(X) profiles | computed on the fly | `figures/make_figures_theory.py` |
| Fig. 3a | Half-Planck-cell bound V₋/2πħ | `vminus_pts.npy` | `scripts/06_vminus_quadrature.py` |
| Fig. 3b | Λ near a conical-intersection seam, y* | computed on the fly | `figures/make_figure_crossings.py` |
| Fig. 3c | Sign test with the omitted-state bound B_k | `bound_random.npy` | `scripts/16_multiband_bound.py` |
| Fig. 4, Sec. IV B | Exact, bare and corrected densities; error of Z₊ against ζ; c(β) | `correction/*.np[yz]` | `correction/` (see its README) |
| Sec. IV C | Torus counts N + C and O(ħ²) scaling; counting at the trapped crossing | `cscan.npy`, `scaling.npy`, `four_count.npy` | `scripts/01`–`04`, `scripts/18` |
| Fig. 5, Table I | LiH curves, ζ against gap, moving vs fixed frame | `lih_scan_adz.npy`, `lih5root.txt`, `lih_outer.pkl`, `lih_table.npy` | `scripts/11`–`14`, `figures/make_figure_lih_v11.py` |
| Fig. 6, Table II | BeH₂ slice at the insertion-path intersection | `beh2_path/*.npy` | `beh2_path/fig_beh2.py` |
| Sec. V C | Wigner weight in the Λ < 0 lobe; wavepacket timing | `ci_wig.npy`, `ci_iso.npy` | `scripts/10`, `scripts/09` |
| Appendix D | ζ procedure | tabulated inputs | `python zeta_tool.py data.csv MU` |

## Supplementary Material

| Item | Content | Data | Script |
|---|---|---|---|
| Fig. S1 | Omitted-state bound: truncation vs refitted models, sign test, LiH C state | `bound_random.npy`, `bound_refit.npy`, `lih_bound.npy` | `scripts/16`, `scripts/17`, `figures/make_figure_bound.py` |
| Fig. S2 | Quantum torus: counts, W_Π vs Λ, convergence, band reorganization | `cscan.npy`, `wconv*.npy`, `sw18.npy`, `sw19.npy`, `counts2.npy` | `scripts/01`, `02`, `04`, `figures/make_figures_theory.py` |
| Fig. S3, Table S1 | Counting and band-resolved thermal sums, four measures; Λ₊ < 0 lobe weights | `four_count.npy`, `four_thermal.npy`, `stair.npy`, `ci_*.npy` | `scripts/08`, `10`, `18`, `figures/make_figures_ab_initio.py` |
| Fig. S4 | Equilibrium: torus partition functions, trapped crossing, δE | `scaling.npy`, `w3b_rows.npy` | `scripts/03`, `05`, `figures/make_figures_theory.py` |
| Fig. S5 | Full LiH analysis including ζ(R) | as Fig. 5 | `figures/make_figures_ab_initio.py` |

`figures/make_figures_theory.py` also writes `Fig_cross.png`, a version-10 figure that version 11 does not use.

Scripts 09, 11, 12, 13, 15 and 18 take 1–15 min each, and the two `correction/disc_gamma.py` runs about 5 min. All other scripts finish in under a minute.

## Models and conventions

- **Atomic units** throughout (ħ = mₑ = e = 1) for the molecular calculations. The model studies use M = 1 with ħ stated explicitly.
- **Trapped crossing** (`src/trapped_crossing.py`): H = P²/2M + ½MΩ²X² + Δσₓ + κXσ_z + (ħγ/M)Pσ_y. The upper band carries Λ₊ = 1 − ζΔ³/|h|³ and δE = +ζΔ³/|h|². Fig. 4 uses M = κ = Δ = 1, Ω = 0.3, ħ = 0.5 and varies γ, so ζ = γ/8.
- **Equilibrium trap** (`src/trap_equilibrium.py`) uses the opposite sign, h_y = −ħγP/M; flipping γ swaps the band that carries the negative region and the sign of δE, consistent with δE = ħ|h|F₋.
- **Quantum torus** (`src/torus.py`, `src/qwz.py`): odd N, Wootters phase-point operators, exact Weyl quantization of the Qi–Wu–Zhang symbol.
- **LiH** (`src/lih_ci.py`): frozen Li 1s core, exact CI of the two valence electrons (PySCF), aug-cc-pVDZ. Γ′ is the electron-translation operator of Tao *et al.*, J. Chem. Phys. **160**, 124101 (2024), projected on the bond.
- **BeH₂** (`beh2_path/`): CAS(4,12)/6-31G**, Be 1s frozen, Γ′ only, Be clamped, M_q = 2m_H, path of Purvis *et al.* (1983) in bohr.

## Requirements

Python ≥ 3.10 with NumPy, SciPy and Matplotlib. PySCF is needed only for the LiH and BeH₂ calculations. Tested with Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11 and PySCF 2.15.

## Citation

If you use this code, please cite L. Nguyen, "The hybrid Liouville volume on phase-space surfaces" (submitted to *J. Chem. Phys.*); the reference will be updated on publication.

## License

MIT — see `LICENSE`.
