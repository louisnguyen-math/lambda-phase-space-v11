"""Phase-space adiabaticity number zeta(X) and the omitted-state sign test.

Eq. (15):  zeta(X) = hbar^2 |gamma(X) d(X)| / (mu Delta(X)),   min_P Lambda = 1 - zeta
Eq. (17) at P = 0:  B_k = sum_j 2 hbar^2 |d_kj gamma_jk| / (mu |E_k - E_j|)
Atomic units (hbar = 1). Input: a CSV file with columns
    X, E_k, E_l, d_kl, gamma_kl [, E_j1, d_kj1, gamma_kj1, E_j2, d_kj2, gamma_kj2, ...]
where k, l are the crossing pair and j1, j2, ... are omitted states (optional).
Usage: python zeta_tool.py data.csv MU      (MU = reduced mass of X in electron masses)
"""
import sys, csv


def analyse(row, mu):
    X, Ek, El, d, g = (float(row[i]) for i in range(5))
    Delta = abs(Ek - El) / 2
    zeta = abs(g * d) / (mu * Delta)
    L_pair = 1 - zeta                         # worst case over the two bands, at P = 0
    rest = [float(v) for v in row[5:] if v.strip()]
    B = sum(2 * abs(rest[i + 1] * rest[i + 2]) / (mu * abs(Ek - rest[i])) for i in range(0, len(rest), 3))
    if L_pair - B > 0:
        verdict = 'positive (certified)'
    elif L_pair + B < 0:
        verdict = 'negative (certified)'
    else:
        verdict = 'unresolved'
    return X, zeta, L_pair, B, verdict


if __name__ == '__main__':
    path, mu = sys.argv[1], float(sys.argv[2])
    with open(path) as f:
        rows = [r for r in csv.reader(f) if r and not r[0].lstrip().startswith(('#', 'X'))]
    print(f'{"X":>10} {"zeta":>11} {"Lambda_pair":>12} {"B_k":>11}  sign of Lambda')
    for r in rows:
        X, z, L, B, v = analyse(r, mu)
        print(f'{X:10.4f} {z:11.3e} {L:12.6f} {B:11.3e}  {v}')
