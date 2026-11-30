# Step 5 — onboard feasibility

Host: macOS-26.5.2-arm64-arm-64bit-Mach-O (arm64), Python 3.14.3; planners run serially, one thread (OMP/BLAS = 1).

## Solve times [s]

| Quantity | N | Median | P95 | Max |
|---|---:|---:|---:|---:|
| Single convex solve (wall) | 360 | 0.0045 | 0.0051 | 0.0081 |
| Single convex solve (solver only) | 360 | 0.0026 | 0.0032 | 0.0039 |
| SCP iteration (wall) | 1094 | 0.2564 | 0.3380 | 0.4329 |
| SCP iteration (solver only) | 1094 | 0.2386 | 0.3200 | 0.4152 |
| Convex (no KOZ) — full plan (wall) | 360 | 0.0231 | 0.0268 | 0.0284 |
| SCP, fixed slots, Sat-2 burns — full plan (wall) | 360 | 0.0259 | 1.6627 | 4.8187 |
| SCP, fixed slots, Sat-2 burns — SCP time per case, solver only | 360 | 0.0000 | 1.5241 | 4.4745 |
| SCP + re-slotting — full plan (wall) | 360 | 0.0658 | 1.9678 | 6.8287 |
| SCP + re-slotting — SCP time per case, solver only | 360 | 0.0000 | 1.7174 | 6.1570 |

## Convergence and failure modes

| method | cases | failed | converged_pct | scp_runs_mean | iters_per_case_mean | iters_per_run_median | iters_per_run_max | hit_max_iters | solver_retries | failed_scp_runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Convex (no KOZ) | 360 | 0 | 100.0 | 0.00 | 0.00 | – | 0 | 0 | 0 | 0 |
| SCP, fixed slots, Sat-2 burns | 360 | 0 | 100.0 | 0.41 | 1.38 | 2.0 | 15 | 0 | 0 | 0 |
| SCP + re-slotting | 360 | 0 | 100.0 | 0.47 | 1.66 | 2.0 | 15 | 0 | 0 | 0 |

## Solver comparison (Step 4 case subset)

| solver | method | cases | solved_pct | koz_ok_pct | t_median_s | t_p95_s | dv_rel_diff_median_pct | dv_rel_diff_max_pct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLARABEL | Convex (no KOZ) | 30 | 100.0 | – | 0.0228 | 0.0262 | +0.0000 | 0.0000 |
| CLARABEL | SCP, fixed slots, Sat-2 burns | 30 | 100.0 | 100.0 | 0.1947 | 1.1188 | +0.0000 | 0.0000 |
| CLARABEL | SCP + re-slotting | 30 | 100.0 | 100.0 | 0.2688 | 3.5653 | +0.0000 | 0.0000 |
| CLARABEL | Single convex solve | 30 | 100.0 | – | 0.0049 | 0.0056 | – | – |
| ECOS | Convex (no KOZ) | 30 | 100.0 | – | 0.0255 | 0.0285 | -0.0000 | 0.0002 |
| ECOS | SCP, fixed slots, Sat-2 burns | 30 | 50.0 | 50.0 | 0.1826 | 0.5183 | -0.0000 | 0.0000 |
| ECOS | SCP + re-slotting | 30 | 90.0 | 90.0 | 0.2666 | 2.5094 | +0.0000 | 103.8801 |
| ECOS | Single convex solve | 30 | 100.0 | – | 0.0046 | 0.0051 | – | – |
| SCS | Convex (no KOZ) | 30 | 100.0 | – | 0.3015 | 1.3823 | +1.3053 | 15.3205 |
| SCS | SCP, fixed slots, Sat-2 burns | 30 | 100.0 | 100.0 | 12.0443 | 45.8641 | +11.5481 | 61.3257 |
| SCS | Single convex solve | 30 | 100.0 | – | 0.0088 | 0.0210 | – | – |

## Time budgets [s]

```json
{
  "initial plan, delay 0.1 orbit": 57.38992815014799,
  "initial plan, delay 0.25 orbit": 143.47482037536994,
  "initial plan, delay 0.5 orbit": 286.9496407507399,
  "initial plan, delay 0.75 orbit": 430.4244611261099,
  "initial plan, delay 1 orbit": 573.8992815014798,
  "closed-loop re-solve (per burn node)": 45.0
}
```

## Feasibility (worst case vs budget; embedded = laptop × slowdown)

| target | method | p95_s | max_s | fits: initial plan, delay 0.1 orbit | fits: initial plan, delay 0.25 orbit | fits: initial plan, delay 0.5 orbit | fits: initial plan, delay 0.75 orbit | fits: initial plan, delay 1 orbit | fits: closed-loop re-solve (per burn node) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Laptop | Convex (no KOZ) | 0.027 | 0.028 | True | True | True | True | True | True |
| Laptop | SCP, fixed slots, Sat-2 burns | 1.663 | 4.819 | True | True | True | True | True | True |
| Laptop | SCP + re-slotting | 1.968 | 6.829 | True | True | True | True | True | True |
| Raspberry Pi 5 (Cortex-A76) | Convex (no KOZ) | 0.121 | 0.128 | True | True | True | True | True | True |
| Raspberry Pi 5 (Cortex-A76) | SCP, fixed slots, Sat-2 burns | 7.482 | 21.684 | True | True | True | True | True | True |
| Raspberry Pi 5 (Cortex-A76) | SCP + re-slotting | 8.855 | 30.729 | True | True | True | True | True | True |
| Raspberry Pi 4 (Cortex-A72) | Convex (no KOZ) | 0.321 | 0.341 | True | True | True | True | True | True |
| Raspberry Pi 4 (Cortex-A72) | SCP, fixed slots, Sat-2 burns | 19.952 | 57.825 | False | True | True | True | True | False |
| Raspberry Pi 4 (Cortex-A72) | SCP + re-slotting | 23.613 | 81.944 | False | True | True | True | True | False |

Benchmark cases exported: 12 → `bench/cases.json`.

## Figures

- `results/step5/fig_solve_time_hist.png`
