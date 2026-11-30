# Step 1 — audit and consistent metrics

Grid: 380 cases (θ 0–180°, 4 magnitudes, 5 delays). Excluded 20 cases that start inside a keep-out at t_delay → **N = 360** is the denominator for every number below (failed solves stay in the denominator).

## Metrics table

| Method | N | Mean ΔV [m/s] | Median ΔV [m/s] | P95 ΔV [m/s] | Mean ΔV vs convex [%] | Median per-case premium [%] | KOZ violated, 10 s grid [%] | KOZ violated, nodes [%] | Converged [%] | Re-slotted [%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two-impulse CW | 360 | 0.4201 | 0.3104 | 1.1654 | +181.9 | +177.1 | 35.0 | 34.7 | 100.0 | 0.0 |
| Convex (no KOZ) | 360 | 0.1490 | 0.1226 | 0.3423 | +0.0 | +0.0 | 41.1 | 40.8 | 100.0 | 0.0 |
| SCP, fixed slots, Sat-2 burns | 360 | 0.1615 | 0.1390 | 0.3492 | +8.4 | +0.0 | 0.0 | 0.0 | 100.0 | 0.0 |
| SCP, fixed slots, all burn | 360 | 0.1615 | 0.1390 | 0.3492 | +8.4 | +0.0 | 0.0 | 0.0 | 100.0 | 0.0 |
| SCP + re-slotting | 360 | 0.1548 | 0.1351 | 0.3429 | +3.9 | +0.0 | 0.0 | 0.0 | 100.0 | 30.8 |

## Branch and bound

```json
{
  "n_factorial": 6,
  "cases": 360,
  "explored_mean": 1.3333333333333333,
  "scp_solves_mean": 0.46944444444444444,
  "pruning_rate_mean_pct": 77.77777777777779,
  "scp_pruning_rate_mean_pct": 92.17592592592594,
  "explored_total": 480,
  "brute_total": 2160,
  "scp_solves_total": 169,
  "explored_hist": {
    "1": 247,
    "2": 109,
    "3": 1,
    "4": 3
  },
  "scp_solves_hist": {
    "0": 213,
    "1": 132,
    "2": 11,
    "3": 1,
    "4": 3
  },
  "brute_cases": 360,
  "bnb_worse_than_brute": 2,
  "bnb_better_than_brute": 7,
  "max_rel_diff": 0.00037260326184704844,
  "same_assignment": 357,
  "time_bnb_total_s": 264.8719207444228,
  "time_brute_total_s": 2782.603704164736
}
```

## Reconciliation with the slide numbers (legacy CSVs)

| case set | N | convex KOZ violations | CW KOZ violations | convex KOZ viol. / 360 | free-drift SCP converged | re-slotted (% of N) | mean premium SCP fixed, binding [%] | mean premium SCP+reslot, binding [%] | median premium SCP fixed, binding [%] | median premium SCP+reslot, binding [%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| grid θ≤170 (360) | 360 | 168 (46.7%) | 144 (40.0%) | 46.7% | 341 | 34.7% | 818.900 | 765.400 | 11.700 | 3.700 |
| clear at t_delay (340) | 340 | 148 (43.5%) | 124 (36.5%) | 41.1% | 321 | 32.6% | 21.300 | 10.800 | 10.600 | 2.500 |
| clear during whole drift (336) | 336 | 145 (43.2%) | 122 (36.3%) | 40.3% | 318 | 32.7% | 21.200 | 10.800 | 10.600 | 2.100 |
| slide set: drift-clear and SCP ≤ 3× bound (333) | 333 | 142 (42.6%) | 119 (35.7%) | 39.4% | 315 | 32.1% | 16.500 | 7.600 | 10.600 | 2.000 |

```json
{
  "n333": 333,
  "conv_viol_333": 142,
  "cw_viol_333": 119,
  "cw_viol_360": 144,
  "ff_conv_333": 315,
  "dropped_by_3x": [
    [
      30.0,
      0.1,
      0.5
    ],
    [
      70.0,
      0.05,
      0.75
    ],
    [
      100.0,
      0.05,
      0.75
    ]
  ],
  "inputs": {
    "lb": "sweep_convex_20261118_174829.csv",
    "cw": "sweep_cw_20261118_174740.csv",
    "fixed": "sweep_scp_convex_20261118_172439.csv",
    "fixed_free": "sweep_scp_free_drift_20261118_170736.csv",
    "swap": "sweep_scp_reslot_convex_20261118_192230.csv",
    "swap_free": "sweep_scp_reslot_free_drift_20261118_173229.csv"
  }
}
```

## Fresh re-run vs legacy CSVs

| method | legacy file | cases compared | max |ΔV diff| [m/s] | cases >0.1% ΔV diff | same assignment | same KOZ verdict |
|---|---:|---:|---:|---:|---:|---:|
| convex | sweep_convex_20261118_174829.csv | 360 | 0.000 | 0 | 360 | 360 |
| cw | sweep_cw_20261118_174740.csv | 360 | 0.000 | 0 | 360 | 360 |
| scp_sat2 | sweep_scp_convex_20261118_172439.csv | 360 | 0.000 | 0 | 360 | 360 |
| scp_reslot | sweep_scp_reslot_convex_20261118_192230.csv | 360 | 0.000 | 0 | 360 | 360 |

## Figures

- `results/step1/fig_dv_ecdf.png`
- `results/step1/fig_koz_violations.png`
- `results/step1/fig_bnb_pruning.png`
