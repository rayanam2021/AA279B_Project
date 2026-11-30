# Step 2 — fuel-balancing objectives

N = 360 cases (start-in-KOZ excluded). Min-max uses ε = 0.001 on the total as a tie-break.

| Method — objective | Total ΔV mean [m/s] | Total ΔV P95 [m/s] | Max per-sat ΔV mean [m/s] | Max per-sat ΔV P95 [m/s] | Max per-sat ΔV worst [m/s] | Spread (max−min) mean [m/s] | Max sat share of total [%] | KOZ violated [%] | Converged [%] | Re-slotted [%] | Neighbours burn [%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SCP, fixed slots, all burn — Sum (min total ΔV) | 0.1615 | 0.3492 | 0.1615 | 0.3492 | 0.3997 | 0.1615 | 100.0 | 0.0 | 100.0 | 0.0 | 0.0 |
| SCP, fixed slots, all burn — Hybrid λ = 0.5 | 0.1622 | 0.3492 | 0.1576 | 0.3429 | 0.3997 | 0.1576 | 98.2 | 0.0 | 100.0 | 0.0 | 4.7 |
| SCP, fixed slots, all burn — Hybrid λ = 1 | 0.1663 | 0.3492 | 0.1527 | 0.3429 | 0.3997 | 0.1527 | 94.4 | 0.0 | 100.0 | 0.0 | 28.9 |
| SCP, fixed slots, all burn — Hybrid λ = 2 | 0.1689 | 0.3492 | 0.1507 | 0.3423 | 0.3997 | 0.1507 | 92.6 | 0.0 | 100.0 | 0.0 | 35.0 |
| SCP, fixed slots, all burn — Min-max | 0.2432 | 0.6211 | 0.1499 | 0.3423 | 0.3997 | 0.1121 | 78.5 | 0.0 | 100.0 | 0.0 | 41.1 |
| SCP + re-slotting — Sum (min total ΔV) | 0.1548 | 0.3429 | 0.1363 | 0.3429 | 0.3997 | 0.1363 | 90.9 | 0.0 | 100.0 | 30.8 | 30.8 |
| SCP + re-slotting — Hybrid λ = 0.5 | 0.1553 | 0.3521 | 0.1281 | 0.2913 | 0.3417 | 0.1281 | 87.9 | 0.0 | 100.0 | 44.4 | 45.0 |
| SCP + re-slotting — Hybrid λ = 1 | 0.1566 | 0.3521 | 0.1264 | 0.2913 | 0.3417 | 0.1264 | 86.1 | 0.0 | 100.0 | 49.7 | 50.3 |
| SCP + re-slotting — Hybrid λ = 2 | 0.1590 | 0.3521 | 0.1247 | 0.2913 | 0.3417 | 0.1247 | 83.2 | 0.0 | 100.0 | 56.9 | 57.5 |
| SCP + re-slotting — Min-max | 0.1698 | 0.3532 | 0.1237 | 0.2913 | 0.3417 | 0.1198 | 76.5 | 0.0 | 100.0 | 68.9 | 70.3 |

## Min-max vs sum, per case

```json
{
  "scp_all": {
    "cases": 360,
    "cases_max_reduced_1pct": 136,
    "median_max_reduction_pct_changed": 9.979258341360758,
    "median_total_increase_pct_changed": 85.54534011810665,
    "worst_max_sum": 0.399669795143785,
    "worst_max_minmax": 0.399669795143785
  },
  "scp_reslot": {
    "cases": 360,
    "cases_max_reduced_1pct": 139,
    "median_max_reduction_pct_changed": 16.582612562043973,
    "median_total_increase_pct_changed": 21.30127970758209,
    "worst_max_sum": 0.399669795143785,
    "worst_max_minmax": 0.3416518177895591
  }
}
```

## Figures

- `results/step2/fig_tradeoff.png`
- `results/step2/fig_max_sat_dv_ecdf_scp_all.png`
- `results/step2/fig_max_sat_dv_ecdf_scp_reslot.png`
