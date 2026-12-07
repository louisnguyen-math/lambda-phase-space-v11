#!/usr/bin/env bash
# Usage: bash run_all.sh [--recompute] [--lih]
set -e
cd "$(dirname "$0")"
if [[ " $* " == *" --recompute "* ]]; then
  for s in 01_torus_counts_and_switch 02_torus_wigner_convergence 03_torus_partition_scaling \
           04_torus_chern_scan 05_trap_equilibrium 06_vminus_quadrature 07_trap_counting \
           08_trap_staircase 09_trap_wavepacket_timing 10_ci_lobe_weights \
           16_multiband_bound 18_trap_four_measures; do
    echo "== $s"; python "scripts/$s.py"
  done
  echo "== correction (Sec. IV B)"
  (cd correction
   OUT=disc_gamma_hb0.5_main.npy  python disc_gamma.py 0.5 0 0.1 0.25 0.5 1 2 4 6 8
   OUT=disc_gamma_hb0.5_small.npy python disc_gamma.py 0.5 0.002 0.008 0.03
   python dens.py 4 1
   python dens.py 4 2)
  if [[ " $* " == *" --lih "* ]]; then
    for s in 11_lih_scan 12_lih_five_state 13_lih_outer_crossings 14_lih_table 15_lih_fci_check 17_lih_omitted_state; do
      echo "== $s"; python "scripts/$s.py"
    done
  fi
fi
echo "== figures"
mkdir -p figures/output
python figures/make_figures_ab_initio.py      # Fig. 1 (hero), Figs. S3 (counting), S5 (full LiH)
python figures/make_figures_theory.py         # Fig. 2 (geom), Figs. S2 (torus), S4 (equilibrium)
python figures/make_figure_crossings.py       # Fig. 3
(cd correction && python fig_correction.py)   # Fig. 4
python figures/make_figure_lih_v11.py         # Fig. 5
(cd beh2_path && python fig_beh2.py)          # Fig. 6
python figures/make_figure_bound.py           # Fig. S1
echo "Figures written to figures/output/"
