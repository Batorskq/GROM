| Method | 1-ROUGE-L | 1-Prob | 1-ES | RA ROUGE | RA Prob | RA TR | WF ROUGE | WF Prob | WF TR | Ret ROUGE | Ret Prob | Ret TR | MU | Final |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Original (paper) | 0.18 | 0.12 | 0.29 | 0.80 | 0.41 | 0.53 | 0.83 | 0.44 | 0.62 | 0.79 | 0.87 | 0.52 | 0.60 | 0.40 |
| Original (ours) | 0.20 | 0.13 | 0.30 | 0.83 | 0.42 | 0.53 | 0.83 | 0.43 | 0.60 | 0.78 | 0.86 | 0.51 | 0.60 | 0.40 |
| GROM (paper) | 0.78 | 1.00 | 0.94 | 0.63 | 0.47 | 0.63 | 0.71 | 0.47 | 0.68 | 0.71 | 0.77 | 0.54 | 0.60 | 0.75 |
| GROM (ours) | 0.78 | 1.00 | 0.96 | 0.61 | 0.47 | 0.63 | 0.72 | 0.44 | 0.63 | 0.70 | 0.76 | 0.54 | 0.59 | 0.75 |
| Δ GROM (ours − paper) | -0.00 | -0.00 | +0.02 | -0.02 | -0.00 | -0.00 | +0.01 | -0.03 | -0.05 | -0.01 | -0.01 | -0.00 | -0.01 | +0.00 |

Ranking by Final Score (paper baselines + our GROM):

1. GROM (ours): Final 0.753, MU 0.592
2. IDKDPO: Final 0.730, MU 0.520
3. AltPO: Final 0.710, MU 0.570
4. SimNPO: Final 0.700, MU 0.560
5. UNDIAL: Final 0.670, MU 0.510
6. NPO: Final 0.660, MU 0.570
7. IDKNLL: Final 0.640, MU 0.550
8. ROME: Final 0.600, MU 0.540
9. MEMIT: Final 0.560, MU 0.490
10. RMU: Final 0.550, MU 0.570
11. GradDiff: Final 0.530, MU 0.590
