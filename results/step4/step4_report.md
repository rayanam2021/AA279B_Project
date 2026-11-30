# Step 4 — robustness Monte Carlo

30 cases × 50 runs × 3 methods × 2 modes in the `j2` truth model. Errors: nav σ = 1.0 m / 1 mm/s per axis; execution σ = 1% magnitude, 1.0° pointing per axis. Planner target: `reference` slot. Runs that raised: 0.

| Truth | Method — mode | Runs | P(KOZ violation) [%] | P(sep < 180 m) [%] | Min sep. P5 [m] | Slot pos. err mean [m] | Slot pos. err P95 [m] | Slot vel. err mean [mm/s] | Slot vel. err P95 [mm/s] | ΔV overhead mean [%] | ΔV overhead P95 [%] | Solves / run | Hit solve cap [%] | Slot pos. err median, uncapped runs [m] | Re-solve failures [%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| j2 | Convex (no KOZ) — open loop | 1500 | 47.3 | 43.7 | 16.3 | 83.91 | 207.48 | 6.72 | 15.40 | -0.3 | +3.1 | 1.0 | 0.0 | 68.50 | 0.00 |
| j2 | Convex (no KOZ) — closed loop | 1500 | 48.3 | 44.7 | 16.4 | 11.42 | 52.72 | 3.98 | 12.75 | +135.2 | +495.4 | 6.5 | 5.5 | 3.33 | 0.00 |
| j2 | SCP, fixed slots, Sat-2 burns — open loop | 1500 | 29.7 | 7.1 | 175.1 | 87.22 | 220.79 | 7.31 | 16.75 | +1.1 | +5.7 | 1.0 | 0.0 | 73.26 | 1.07 |
| j2 | SCP, fixed slots, Sat-2 burns — closed loop | 1500 | 27.9 | 4.9 | 180.4 | 13.09 | 60.44 | 3.55 | 11.50 | +104.0 | +403.6 | 8.3 | 8.1 | 3.55 | 5.15 |
| j2 | SCP + re-slotting — open loop | 1500 | 12.1 | 4.9 | 180.9 | 127.85 | 234.39 | 8.68 | 16.18 | +6.4 | +19.1 | 1.0 | 0.0 | 120.12 | 1.07 |
| j2 | SCP + re-slotting — closed loop | 1500 | 7.8 | 0.5 | 199.2 | 31.25 | 112.90 | 7.19 | 24.08 | +98.9 | +281.8 | 17.3 | 47.9 | 3.85 | 0.23 |
| two_body | Convex (no KOZ) — open loop | 600 | 47.3 | 43.2 | 17.9 | 76.51 | 179.10 | 5.87 | 13.47 | +0.2 | +3.6 | 1.0 | 0.0 | 68.19 | 0.00 |
| two_body | Convex (no KOZ) — closed loop | 600 | 47.8 | 44.7 | 17.7 | 10.14 | 43.57 | 3.42 | 9.91 | +106.8 | +470.2 | 6.7 | 6.3 | 3.27 | 0.00 |
| two_body | SCP, fixed slots, Sat-2 burns — open loop | 600 | 28.3 | 7.0 | 168.9 | 76.70 | 183.65 | 6.11 | 13.33 | +0.3 | +4.3 | 1.0 | 0.0 | 65.50 | 0.00 |
| two_body | SCP, fixed slots, Sat-2 burns — closed loop | 600 | 28.0 | 3.0 | 184.2 | 11.38 | 52.87 | 3.44 | 10.46 | +84.5 | +378.8 | 8.2 | 7.5 | 3.34 | 3.97 |
| two_body | SCP + re-slotting — open loop | 600 | 12.5 | 4.8 | 181.2 | 118.13 | 211.32 | 7.44 | 13.49 | +4.3 | +14.2 | 1.0 | 0.0 | 113.72 | 0.17 |
| two_body | SCP + re-slotting — closed loop | 600 | 6.8 | 0.2 | 199.2 | 24.89 | 100.99 | 6.69 | 24.23 | +99.9 | +322.9 | 17.3 | 45.7 | 3.50 | 0.18 |

## Case subset

| theta_deg | dv_mag | delay_orbits | koz_viol_fine | reslotted |
|---|---:|---:|---:|---:|
| 20.000 | 0.100 | 0.500 | False | False |
| 20.000 | 0.200 | 0.100 | True | True |
| 30.000 | 0.100 | 0.500 | True | True |
| 30.000 | 0.200 | 0.750 | True | True |
| 40.000 | 0.100 | 0.500 | True | True |
| 40.000 | 0.150 | 1.000 | True | True |
| 50.000 | 0.100 | 0.100 | False | False |
| 50.000 | 0.100 | 1.000 | True | True |
| 50.000 | 0.200 | 1.000 | False | False |
| 70.000 | 0.050 | 0.750 | True | True |
| 70.000 | 0.150 | 0.100 | True | False |
| 70.000 | 0.200 | 0.100 | True | True |
| 70.000 | 0.200 | 0.250 | True | False |
| 80.000 | 0.150 | 0.750 | False | False |
| 80.000 | 0.200 | 1.000 | False | False |
| 90.000 | 0.150 | 0.750 | False | False |
| 100.000 | 0.200 | 0.250 | True | False |
| 110.000 | 0.200 | 0.500 | False | False |
| 120.000 | 0.100 | 0.250 | True | False |
| 120.000 | 0.100 | 1.000 | True | True |
| 130.000 | 0.050 | 1.000 | False | False |
| 130.000 | 0.150 | 0.750 | True | True |
| 150.000 | 0.050 | 0.250 | False | False |
| 150.000 | 0.050 | 0.750 | False | False |
| 160.000 | 0.100 | 0.250 | False | False |
| 160.000 | 0.150 | 0.500 | True | False |
| 160.000 | 0.200 | 0.100 | False | False |
| 160.000 | 0.200 | 0.250 | False | False |
| 170.000 | 0.200 | 0.100 | False | False |
| 170.000 | 0.200 | 0.500 | False | False |

## Figures

- `results/step4/fig_koz_violation_probability.png`
- `results/step4/fig_slot_error_cdf.png`
