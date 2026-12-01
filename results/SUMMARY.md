# Musical Chairs — interview extension: summary

Every number below is read from `results/` by `python -m study.summary`. Regenerate everything with `.venv/bin/python -m study.run_all` (parameters and seed: `config/study.toml`). Case set: 380-case grid (θ 0–180°, 4 magnitudes, 5 delays), minus the 20 cases where the hit satellite is already inside a keep-out at t_delay → **N = 360** for every sweep metric. KOZ violation = minimum pairwise separation < 200 m during [t_delay, tf].

## Key numbers (slide-ready)

**Step 1 — consistent metrics (CW, N = 360)**

| Method | Mean ΔV [m/s] | Median ΔV [m/s] | P95 ΔV [m/s] | Mean vs convex | KOZ violated | Converged |
|---|---:|---:|---:|---:|---:|---:|
| Two-impulse CW | 0.420 | 0.310 | 1.165 | +181.9% | 35.0% | 100% |
| Convex (no KOZ) | 0.149 | 0.123 | 0.342 | +0.0% | 41.1% | 100% |
| SCP, fixed slots, Sat-2 burns | 0.162 | 0.139 | 0.349 | +8.4% | 0.0% | 100% |
| SCP, fixed slots, all burn | 0.161 | 0.139 | 0.349 | +8.4% | 0.0% | 100% |
| SCP + re-slotting | 0.155 | 0.135 | 0.343 | +3.9% | 0.0% | 100% |

Branch and bound: 1.33 of 6 assignments evaluated per case (**pruning rate 78%**), 0.47 full SCP solves per case (92% of SCP solves avoided); same optimum as brute force in all 360 cases (max difference 0.037%, solver tolerance), 10.5× less compute.

**Step 2 — objectives (CW, N = 360)**

| Method | Objective | Total ΔV mean | Max-sat ΔV mean | Max-sat ΔV P95 | Max-sat ΔV worst | Spread mean | KOZ violated | Converged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SCP, fixed slots, all burn | sum | 0.161 | 0.161 | 0.349 | 0.400 | 0.161 | 0.0% | 100% |
| SCP, fixed slots, all burn | hybrid λ=0.5 | 0.162 | 0.158 | 0.343 | 0.400 | 0.158 | 0.0% | 100% |
| SCP, fixed slots, all burn | hybrid λ=1 | 0.166 | 0.153 | 0.343 | 0.400 | 0.153 | 0.0% | 100% |
| SCP, fixed slots, all burn | hybrid λ=2 | 0.169 | 0.151 | 0.342 | 0.400 | 0.151 | 0.0% | 100% |
| SCP, fixed slots, all burn | minmax | 0.243 | 0.150 | 0.342 | 0.400 | 0.112 | 0.0% | 100% |
| SCP + re-slotting | sum | 0.155 | 0.136 | 0.343 | 0.400 | 0.136 | 0.0% | 100% |
| SCP + re-slotting | hybrid λ=0.5 | 0.155 | 0.128 | 0.291 | 0.342 | 0.128 | 0.0% | 100% |
| SCP + re-slotting | hybrid λ=1 | 0.157 | 0.126 | 0.291 | 0.342 | 0.126 | 0.0% | 100% |
| SCP + re-slotting | hybrid λ=2 | 0.159 | 0.125 | 0.291 | 0.342 | 0.125 | 0.0% | 100% |
| SCP + re-slotting | minmax | 0.170 | 0.124 | 0.291 | 0.342 | 0.120 | 0.0% | 100% |

**Step 3 — open-loop execution of the CW plans in nonlinear dynamics (N = 360 each)**

| Plan | Dynamics | Slot pos. err mean [m] | P95 [m] | Slot vel. err mean [mm/s] | KOZ violated (1 s) | Sep. < 195 m | Min sep. [m] | Between-node-only viol. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Two-impulse CW | CW | 0.00 | 0.00 | 0.00 | 35.0% | 34.2% | 0.1 | 1 |
| Two-impulse CW | Two-body | 0.17 | 0.78 | 0.07 | 35.0% | 34.2% | 0.2 | 1 |
| Two-impulse CW | Two-body + J2 | 5.96 | 16.14 | 8.25 | 35.3% | 34.4% | 0.9 | 1 |
| Two-impulse CW | J2 + drag | 5.98 | 16.18 | 8.25 | 35.3% | 34.4% | 0.9 | 1 |
| Convex (no KOZ) | CW | 0.00 | 0.00 | 0.00 | 41.1% | 40.3% | 0.1 | 1 |
| Convex (no KOZ) | Two-body | 0.07 | 0.26 | 0.06 | 41.1% | 40.3% | 0.0 | 1 |
| Convex (no KOZ) | Two-body + J2 | 2.78 | 6.10 | 2.72 | 41.1% | 40.6% | 1.5 | 0 |
| Convex (no KOZ) | J2 + drag | 2.83 | 6.29 | 2.72 | 41.1% | 40.6% | 1.5 | 0 |
| SCP, fixed slots, Sat-2 burns | CW | 0.11 | 0.89 | 0.01 | 0.0% | 0.0% | 200.4 | 0 |
| SCP, fixed slots, Sat-2 burns | Two-body | 0.17 | 1.03 | 0.06 | 0.0% | 0.0% | 200.4 | 0 |
| SCP, fixed slots, Sat-2 burns | Two-body + J2 | 2.92 | 6.76 | 2.78 | 24.7% | 0.0% | 195.1 | 5 |
| SCP, fixed slots, Sat-2 burns | J2 + drag | 2.97 | 6.89 | 2.78 | 24.7% | 0.0% | 195.0 | 5 |
| SCP + re-slotting | CW | 0.00 | 0.00 | 0.00 | 0.0% | 0.0% | 200.5 | 0 |
| SCP + re-slotting | Two-body | 0.07 | 0.26 | 0.06 | 0.0% | 0.0% | 200.5 | 0 |
| SCP + re-slotting | Two-body + J2 | 3.43 | 8.67 | 3.29 | 8.3% | 0.0% | 195.1 | 0 |
| SCP + re-slotting | J2 + drag | 3.47 | 8.82 | 3.29 | 8.3% | 0.0% | 195.0 | 0 |

**Step 4 — Monte Carlo with navigation + execution errors**

| Truth | Method | Mode | Runs | P(KOZ viol.) | P(sep < 180 m) | Slot pos. err mean [m] | P95 [m] | Slot vel. err mean [mm/s] | ΔV overhead vs nominal | Re-solve failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| j2 | Convex (no KOZ) | open | 1500 | 47.3% | 43.7% | 83.9 | 207.5 | 6.72 | -0% | 0.0% |
| j2 | Convex (no KOZ) | closed | 1500 | 48.3% | 44.7% | 11.4 | 52.7 | 3.98 | +135% | 0.0% |
| j2 | SCP, fixed slots, Sat-2 burns | open | 1500 | 29.7% | 7.1% | 87.2 | 220.8 | 7.31 | +1% | 1.1% |
| j2 | SCP, fixed slots, Sat-2 burns | closed | 1500 | 27.9% | 4.9% | 13.1 | 60.4 | 3.55 | +104% | 5.1% |
| j2 | SCP + re-slotting | open | 1500 | 12.1% | 4.9% | 127.9 | 234.4 | 8.68 | +6% | 1.1% |
| j2 | SCP + re-slotting | closed | 1500 | 7.8% | 0.5% | 31.3 | 112.9 | 7.19 | +99% | 0.2% |
| two_body | Convex (no KOZ) | open | 600 | 47.3% | 43.2% | 76.5 | 179.1 | 5.87 | +0% | 0.0% |
| two_body | Convex (no KOZ) | closed | 600 | 47.8% | 44.7% | 10.1 | 43.6 | 3.42 | +107% | 0.0% |
| two_body | SCP, fixed slots, Sat-2 burns | open | 600 | 28.3% | 7.0% | 76.7 | 183.7 | 6.11 | +0% | 0.0% |
| two_body | SCP, fixed slots, Sat-2 burns | closed | 600 | 28.0% | 3.0% | 11.4 | 52.9 | 3.44 | +85% | 4.0% |
| two_body | SCP + re-slotting | open | 600 | 12.5% | 4.8% | 118.1 | 211.3 | 7.44 | +4% | 0.2% |
| two_body | SCP + re-slotting | closed | 600 | 6.8% | 0.2% | 24.9 | 101.0 | 6.69 | +100% | 0.2% |

**Step 5 — solve times on the laptop (single thread) [s]**

| Quantity | N | Median | P95 | Max |
|---|---:|---:|---:|---:|
| Single convex solve (wall) | 360 | 0.004 | 0.005 | 0.008 |
| Single convex solve (solver only) | 360 | 0.003 | 0.003 | 0.004 |
| SCP iteration (wall) | 1094 | 0.256 | 0.338 | 0.433 |
| SCP iteration (solver only) | 1094 | 0.239 | 0.320 | 0.415 |
| Convex (no KOZ) — full plan (wall) | 360 | 0.023 | 0.027 | 0.028 |
| SCP, fixed slots, Sat-2 burns — full plan (wall) | 360 | 0.026 | 1.663 | 4.819 |
| SCP, fixed slots, Sat-2 burns — SCP time per case, solver only | 360 | 0.000 | 1.524 | 4.474 |
| SCP + re-slotting — full plan (wall) | 360 | 0.066 | 1.968 | 6.829 |
| SCP + re-slotting — SCP time per case, solver only | 360 | 0.000 | 1.717 | 6.157 |

## Step summaries

**Step 1: audit.** One script (`study/step1.py`) re-runs all five methods from scratch on one case set, with one KOZ definition. The fresh run reproduces the legacy CSVs exactly: zero ΔV difference on all 360 cases for convex, CW, SCP and SCP + re-slotting. The inconsistent slide numbers came from mixed denominators and from mixing runs, not from different physics (Appendix A):
- **43% vs 39%:** both are the same 142 convex KOZ violations. "43%" divides by the 333-case slide set (142/333 = 42.6%); "39%" divides by the full 360-case grid (142/360 = 39.4%).
- **The 333 set** comes from three choices: dropping 24 cases that touch a KOZ during the drift, using the better of two SCP warm starts, and dropping the 3 cases where SCP cost more than 3× the lower bound. The last of these removes SCP's worst cases, which biases the comparison in SCP's favour.
- **"315 converged"** counts the free-drift warm start, not the convex warm start behind the headline numbers (which converges in 100% of cases).
- **+52% / +21%** don't reproduce from current code. The closest match is an older SCP run with a two-impulse warm start (+54.7% mean premium over the 340 clear cases), which the convex warm start replaced.

On the consistent set (N = 360):
- Convex violates the KOZ in **41.1%** of cases and two-impulse CW in **35.0%**.
- SCP costs **+8.4%** mean ΔV over the KOZ-free optimum, and SCP + re-slotting **+3.9%**. Restricted to the 148 cases where the KOZ actually binds, those become +21.3% and +10.8% (means) or +10.6% and +2.5% (medians).
- Re-slotting is chosen in **30.8%** of all cases and in 75% of binding cases.
- **The new arm, fixed slots with all satellites allowed to burn, never moves the neighbours** and costs the same as Sat-2 alone. So all of the re-slotting saving comes from swapping slots, not from letting the neighbours burn.
- **Branch and bound** evaluates 1.33 of the 3! = 6 assignments per case (78% pruned) and runs the full SCP on 0.47 per case (92% avoided). It returns the brute-force optimum in every case, to within solver tolerance, using 10.5× less compute. With n = 3 the absolute saving is small; the bound matters as n! grows.
- **Out of plane:** `docs/out_of_plane.md` derives why cross-track motion is decoupled, bounded and non-drifting, and why the in-plane sweep is the conservative case for the KOZ.
- **Contributions:** the git summary is in `results/step1/contributions.md`.

**Step 2: fuel balancing.** Min-max is implemented in epigraph form: minimize t subject to fuelᵢ ≤ t for every satellite, which stays an SOCP. It runs unchanged inside the SCP loop and the branch-and-bound search; the bound stays valid because the objective is non-decreasing in every satellite's fuel. The hybrid objective is total ΔV + λ·max per-satellite ΔV. The results depend entirely on whether slots can swap:
- **Fixed slots:** Sat-2 must fly home regardless, so balancing can only share KOZ dodges with the neighbours. Min-max cuts the mean worst-satellite ΔV by 7% (0.161 → 0.150 m/s) but raises total ΔV by **51%**, and leaves the sweep-worst case unchanged (0.400 m/s).
- **Re-slotting:** a swap moves load onto the neighbours. Hybrid λ = 1 cuts the worst-loaded satellite's mean ΔV by 7%, its P95 by **15%** (0.343 → 0.291 m/s) and the sweep-worst case by **15%** (0.400 → 0.342 m/s), for **+1.2%** total ΔV, while choosing swaps in 50% of cases instead of 31%.
- **Pure min-max** gains almost nothing more (worst-satellite mean 0.124 vs 0.126 m/s) and costs +9.7% total ΔV.
- **Degenerate case:** without a small tie-break weight (ε) on the total, min-max is degenerate, because satellites below the max can waste fuel. A unit test demonstrates this.
- **Recommendation:** use SCP + re-slotting with the hybrid objective at λ ≈ 1 (0.5–1 is a flat optimum). For about 1% total ΔV it matches min-max's full reduction of the worst-case and P95 per-satellite fuel, and about 80% of its reduction in the mean. KOZ safety (0% violations) and convergence (100%) are unchanged for every objective.

**Step 3: beyond CW.** Every Step 1 and Step 2 plan (4,680 plans) is re-flown open loop in three nonlinear models: two-body, two-body + J2, and J2 + drag. The integrator is DOP853 (rtol 10⁻¹², atol 10⁻⁸), and separation is checked every 1 s. The checks:
- **Energy:** conserved to 3×10⁻¹² in two-body, and in J2 when the J2 potential is included.
- **Frame round trip:** rectilinear and curvilinear transforms return the original state to 10⁻⁹ m (unit tests).
- **Free drift vs the CW STM:** after 3.15 orbits and 10 km of drift, the free-drift error is **0.78 m in curvilinear coordinates** but **8.1 m in rectilinear Hill coordinates**. CW is far more accurate when its state is read as arc lengths. This matters in Step 4.

Where CW breaks down:
1. **Nonlinearity alone (two-body) is negligible:** slot error is 0.07–0.17 m mean and at most about 1 m P95 (partly bug B3), and grows with disturbance × delay.
2. **J2 dominates:** about 3 m mean, 6–9 m P95 and 3 mm/s slot error for the optimised planners, and 6 m mean / 16 m P95 for the two-impulse baseline. J2 stretches the formation itself by about 1.2 m over the horizon, which CW cannot represent. Drag adds about 0.05 m, because the satellites are identical.
3. **Safety margin is too thin under J2:** the SCP plans are safe in CW but skim the boundary (minimum 200.4 m, with a 0.5 m margin). Under J2, **25% of fixed-slot and 8% of re-slotting plans dip below 200 m**, but never below 195 m (194.2 m in the worst variant, hybrid λ = 2). A margin of about 6 m (3% of the KOZ radius) would cover the J2 error.
4. **Sampling between nodes is not the issue:** violations that occur only between the 90 s nodes are rare (0–5 of 360 per method). The planner already enforces the KOZ every 15 s.

**Step 4: robustness Monte Carlo.** The setup:
- **Cases:** 30 cases stratified by reaction delay × whether the KOZ binds, × 50 runs × 3 methods × 2 modes, in the J2 truth model (9,000 runs). A two-body diagnostic adds 3,600 runs, so the cost of the error sources can be separated from J2 model mismatch.
- **Errors:** navigation error of 1 m and 1 mm/s per axis, and execution error of 1% magnitude and 1° pointing.
- **Modes:** open loop solves once at t_delay from the noisy estimate. Closed loop re-estimates and re-solves at every burn of the current plan.

Results:
- **Open loop is not acceptable.** Millimetre-per-second velocity errors grow into along-track drift of about 3·δv·t over two orbits. Mean slot error is **84–128 m** (P95 207–234 m) against a 1 km spacing. KOZ violation probability is 12% for SCP + re-slotting and 30% for fixed-slot SCP, with the closest approach in the worst 5% of runs at 175–181 m.
- **Closed loop fixes accuracy and most of the safety.** Runs that complete the loop end at a **3.3–3.9 m median** slot error, the same J2 floor as Step 3. For SCP + re-slotting it cuts the KOZ violation probability from 12.1% to **7.8%** and P(separation < 180 m) from 4.9% to **0.5%**. The closest approach in the worst 5% of runs rises from 181 m to 199 m, so the remaining incursions are about 1 m deep.
- **Fixed-slot SCP gains less** (29.7% → 27.9% violations), because re-planning from a noisy estimate with only 0.5 m of margin keeps skimming the boundary.
- **Convex has no KOZ constraint**, so its violation rate stays around 47% in both modes.
- **Re-solve failures are rare and benign: 0.2–5%.** Every one is "the CW plan from this estimate is predicted to enter the KOZ", and the previous plan is kept.
- **The cost:** closed loop roughly doubles ΔV, **+99% to +135%** mean (P95 +280% to +500%) under J2. It is still **+85% to +107% in two-body**, so the error sources drive it, not J2.
  - The mechanism is the shrinking horizon with a hard terminal constraint at a fixed tf. An error discovered late has to be removed over a very short arc, which is expensive.
  - Raw estimates without a filter make it worse: each re-solve chases fresh white noise.
  - For SCP + re-slotting, 48% of runs hit the 20-solve cap and finish open loop, which is where the 30–110 m tail comes from.

**Conclusion:** closed-loop re-planning is necessary, but naive per-burn re-solving is too expensive to fly. Before it's flight-worthy it needs:
- a navigation filter;
- a re-plan deadband (re-solve only when the predicted miss exceeds a tolerance) with a soft terminal constraint;
- a KOZ margin of about 10 m (3σ navigation error plus J2) instead of 0.5 m;
- a J2-aware planning model.

None of these mitigations is implemented yet.

**Step 5: onboard feasibility.** Every planner was timed serially, single-threaded, on an idle laptop (Apple M5, Python 3.14, CVXPY 1.9.3 + Clarabel 0.11.1).

Solve times:
- **Single convex solve:** 4.5 ms median, of which 2.6 ms is the solver itself.
- **One SCP iteration:** 0.26 s median and 0.43 s max. About 93% of that is solver time, so CVXPY's own overhead is small.
- **Full plans:**

  | Planner | Median | P95 | Max |
  |---|---|---|---|
  | Convex | 23 ms | — | — |
  | Fixed-slot SCP | 26 ms | 1.7 s | 4.8 s |
  | SCP + re-slotting (branch and bound) | 66 ms | 2.0 s | 6.8 s |

  Most cases need no SCP at all, because the KOZ-free optimum is already safe.

Convergence and failures:
- **Nominal sweep:** SCP converged in 100% of cases, with a median of 2 iterations per run and a max of 15. No run hit the 50-iteration cap and no solver failures occurred.
- **Failure modes seen elsewhere:** Clarabel's `NumericalError` on states with a cross-track component (bug B4, handled by the retry chain), and in closed loop 0.2–5% of re-solves returning a plan CW predicts to be unsafe.

Alternative solvers:
- **ECOS** is as fast but **fails on 50%** of fixed-slot and 10% of re-slotting KOZ-binding subproblems, and returned one plan 104% off.
- **SCS** is about **60× slower** and +11.5% median ΔV off, because a first-order solver is too inaccurate here.
- **OSQP** doesn't apply: the problem is an SOCP, not a QP.
- **Clarabel is the right choice.**

Budget **[CONFIRM]:**
- **Initial plan:** must finish within 10% of the reaction-delay window, 57 s at 0.1 orbit up to 574 s at 1 orbit.
- **Closed-loop re-solve:** must finish within 45 s.

Verdict:
- **Laptop:** the worst case (6.8 s) fits every budget with at least 6× margin.
- **Raspberry Pi 5 (estimate, ×4.5 single-core slowdown):** P95 8.9 s and worst case 31 s, which fits all budgets but is tight against the 45 s re-solve budget.
- **Raspberry Pi 4 (estimate, ×12):** P95 24 s and worst case 82 s, which misses the 0.1-orbit delay and the re-solve budget on worst-case geometries.
- **Overall:** feasible on a Pi-5-class processor even in Python. A radiation-hardened flight CPU, one to two orders of magnitude slower, would need:
  - a code-generated solver;
  - KOZ-constraint screening (only constraints near activity);
  - warm starts.

`bench/pi_benchmark.py` (with pinned `bench/requirements-pi.txt` and ARM setup steps in `bench/README.md`) runs 12 representative cases, chosen to span the full range of re-slotting solve times, to replace the estimate with measurements. **It has not been run on Pi hardware.**

## Bugs and issues found (and their effect on the original numbers)

| # | Type | Issue | Effect on the original results |
|---|---|---|---|
| B1 | Reporting | Slide 9's 43% = 142/333 and the comparison table's 39% = 142/360: the same numerator over two different denominators. CW's 35% is 119/333 (35.7%) or 124/360 (34.4%). | On the consistent N = 360 set, convex is **41.1%** and CW **35.0%**. |
| B2 | Selection bias | The 333-case set drops the 3 cases where SCP cost more than 3× the bound and takes the better of two warm starts. | Removed: N = 360, only start-in-KOZ cases excluded (your decision). |
| B2b | Stale numbers | "+52% SCP / +21% re-slot" don't reproduce. The closest is the older two-impulse warm-start run (+54.7%). "315 converged" counts the free-drift start. "36% swaps" doesn't reproduce either. | Current: +8.4% / +3.9% mean over all cases; +21.3% / +10.8% on KOZ-binding cases; 30.8% of cases swap; 100% converge. **[CONFIRM which run the slides used]** |
| B3 | Code | SCP plans drop burns below `burn_floor` (10⁻⁵ m/s) **without re-targeting**, leaving up to **3.1 m** terminal miss in CW (30 of 360 fixed-slot cases above 0.1 m). The convex path already re-targets. | Fix: `ScpConfig.polish_scp` (Appendix B). ΔV changes by at most 0.055%; KOZ verdicts and swap choices are unchanged; the miss drops to 0. **Reported results keep the legacy behaviour (`polish_scp = false`) [CONFIRM: rerun with the fix on?]** |
| B4 | Robustness | Clarabel hits `NumericalError` on SCP subproblems with nonzero cross-track state, which every closed-loop re-solve under J2 or navigation noise has. | Fix: retry with Clarabel `static_regularization_constant = 1e-7`, then SCS. No effect on Steps 1–2 (no failures there). |
| B5 | Stale input | `make_slide_figures.py` points at a missing CSV (`…reslot_convex_20261118_160804.csv`) and silently uses the newest file instead. | None: the fallback reproduces `numbers.json` (111 swaps, 148 binding). |
| B6 | Metadata | The JSON settings file for `sweep_scp_convex_20261118_172439` lists θ 0–170°, but the CSV has 380 rows (θ up to 180°), probably from a resumed run. `analyze_sweep.py` reads 3D-sweep files that aren't in the repo. | None. |
| B7 | Modelling pitfall (Step 4) | Feeding **rectilinear** Hill states to the CW planner introduces a fictitious radial offset of y²/2r (0.86 m at 3.4 km), which the planner "corrects". With perfect navigation this alone causes a 65 m slot miss. | Steps 3–4 use **curvilinear** relative states and satellite-local burn axes (`cwsim/frames.py`); both conventions are switchable in the config. |

## Assumptions (✅ = from your brief or the code; [CONFIRM] = please check)

- ✅ 3 satellites, 1 km along-track spacing, circular LEO at 550 km, 51.6° inclination, recovery horizon 2.15 orbits after the delay, KOZ 200 m, burns at 90 s nodes. ΔV and fuel limits are effectively unconstrained (1000 m/s, 10⁶ m/s), as in the legacy config.
- ✅ Cases where the hit satellite starts inside a KOZ at t_delay are excluded (20 of 380).
- [CONFIRM] θ grid of 0–180° inclusive in 10° steps (the old slide analysis stopped at 170°). θ = 180° adds 20 cases, none starting inside a KOZ. The 180–360° half isn't symmetric in CW (Coriolis terms) and isn't swept.
- [CONFIRM] Headline KOZ violation is sampled every 10 s (the planner's post-check). Node-only (90 s) values are reported alongside and differ by at most 0.3 percentage points; Step 3 checks every 1 s.
- [CONFIRM] Min-max uses a tie-break weight ε = 10⁻³ on the total; hybrid λ ∈ {0.5, 1, 2}.
- [CONFIRM] Step 3 parameters:
  - J2 = 1.08263×10⁻³.
  - Drag: exponential atmosphere with ρ₀ = 5×10⁻¹³ kg/m³ at 550 km and scale height H = 60 km. C_D·A/m = 0.022 m²/kg, the same for all satellites.
  - The reference chief is a virtual satellite on a circular osculating orbit. Satellites start phased along that orbit, and slots are defined as where an unperturbed satellite actually ends up in that model.
  - "Reached the slot" means within 1 m and 1 mm/s.
- [CONFIRM] Step 4 parameters:
  - Navigation error: σ = 1 m and 1 mm/s per LVLH axis, white noise, independent per satellite, no filter.
  - Execution error: 1% magnitude, 1° pointing per perpendicular axis (mean pointing error 1.25°).
  - Truth model: J2, with two-body as a diagnostic.
  - Open loop: solve once at t_delay from the noisy estimate.
  - Closed loop: re-solve at each burn time of the current plan, at most 20 solves per run.
  - The planner targets the J2 slot state at tf.
  - 30 cases stratified by delay × KOZ-binding (seed 20261129), 50 runs per case (20 for the two-body diagnostic): 1,500 and 600 runs per arm.
- [CONFIRM] Step 5 time budget: the initial plan must finish within 10% of the reaction-delay window (57 s at 0.1 orbit), and a closed-loop re-solve within half a burn-node interval (45 s). The embedded estimate scales the laptop's single-core times by 4.5× (Pi 5) and 12× (Pi 4). These ratios are approximate; the benchmark script exists to replace them with measurements.
- [CONFIRM] Contributions: `git blame` shows the last committer of each line, which can't show pair programming or AI assistance. "Julian Brown" and "Julian-Cole-B" look like one person.

## Suggested slide plots

| Step | Plot | Path |
|---|---|---|
| 1 | KOZ violations by method (consistent N) | `results/step1/fig_koz_violations.png` |
| 1 | Branch and bound vs brute force | `results/step1/fig_bnb_pruning.png` |
| 2 | Total vs worst-satellite ΔV trade-off | `results/step2/fig_tradeoff.png` |
| 2 | Worst-satellite ΔV distribution by objective | `results/step2/fig_max_sat_dv_ecdf_scp_reslot.png` |
| 3 | Where CW breaks down (two-body vs J2 slot error) | `results/step3/fig_cw_breakdown.png` |
| 3 | Slot error histograms by dynamics model | `results/step3/fig_slot_error_scp_reslot.png` |
| 4 | KOZ violation probability, open vs closed loop | `results/step4/fig_koz_violation_probability.png` |
| 4 | Slot error distributions, open vs closed loop | `results/step4/fig_slot_error_cdf.png` |
| 5 | Solve-time histogram against the budget | `results/step5/fig_solve_time_hist.png` |

## Appendix A — where the original slide numbers came from

| case set | N | convex KOZ violations | CW KOZ violations | convex KOZ viol. / 360 | free-drift SCP converged | re-slotted (% of N) | mean premium SCP fixed, binding [%] | mean premium SCP+reslot, binding [%] | median premium SCP fixed, binding [%] | median premium SCP+reslot, binding [%] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| grid θ≤170 (360) | 360 | 168 (46.7%) | 144 (40.0%) | 46.7% | 341 | 34.7% | 818.9 | 765.4 | 11.7 | 3.7 |
| clear at t_delay (340) | 340 | 148 (43.5%) | 124 (36.5%) | 41.1% | 321 | 32.6% | 21.3 | 10.8 | 10.6 | 2.5 |
| clear during whole drift (336) | 336 | 145 (43.2%) | 122 (36.3%) | 40.3% | 318 | 32.7% | 21.2 | 10.8 | 10.6 | 2.1 |
| slide set: drift-clear and SCP ≤ 3× bound (333) | 333 | 142 (42.6%) | 119 (35.7%) | 39.4% | 315 | 32.1% | 16.5 | 7.6 | 10.6 | 2.0 |

Fresh re-run vs the legacy CSVs (same code, same settings):

| method | legacy file | cases compared | max |ΔV diff| [m/s] | cases >0.1% ΔV diff | same assignment | same KOZ verdict |
|---|---:|---:|---:|---:|---:|---:|
| convex | sweep_convex_20261118_174829.csv | 360 | 0.0 | 0 | 360 | 360 |
| cw | sweep_cw_20261118_174740.csv | 360 | 0.0 | 0 | 360 | 360 |
| scp_sat2 | sweep_scp_convex_20261118_172439.csv | 360 | 0.0 | 0 | 360 | 360 |
| scp_reslot | sweep_scp_reslot_convex_20261118_192230.csv | 360 | 0.0 | 0 | 360 | 360 |

## Appendix B — measured effect of bug fix B3 (`polish_scp`)

| Quantity | scp_sat2 | scp_all | scp_reslot |
|---|---:|---:|---:|
| dv_mean_old | 0.1615 | 0.1615 | 0.1548 |
| dv_mean_new | 0.1615 | 0.1615 | 0.1548 |
| dv_max_rel_change_pct | 0.05192 | 0.05506 | 0.007881 |
| term_err_max_old_m | 3.143 | 3.352 | 0.3173 |
| term_err_max_new_m | 1.362e-10 | 1.282e-10 | 1.282e-10 |
| cases_err_gt_0p1m_old | 30 | 29 | 4 |
| cases_err_gt_0p1m_new | 0 | 0 | 0 |
| koz_viol_old | 0 | 0 | 0 |
| koz_viol_new | 0 | 0 | 0 |
| min_sep_old | 200.4 | 200.3 | 200.5 |
| min_sep_new | 200.4 | 200.4 | 200.5 |
| reslotted_old | 0 | 0 | 111 |
| reslotted_new | 0 | 0 | 111 |

## Appendix C — Step 3 sanity checks

Free drift after the disturbance, nonlinear two-body vs CW STM (worst over magnitudes, θ ∈ {0°, 90°}):

| Coordinates | Orbits | Separation [m] | Pos. error [m] | Vel. error [mm/s] |
|---|---:|---:|---:|---:|
| curvilinear | 0.50 | 1870 | 0.188 | 0.145 |
| curvilinear | 1.00 | 3443 | 0.363 | 0.199 |
| curvilinear | 2.00 | 6887 | 0.726 | 0.398 |
| curvilinear | 3.15 | 10257 | 0.779 | 1.028 |
| rectilinear | 0.50 | 1870 | 0.166 | 0.252 |
| rectilinear | 1.00 | 3443 | 0.930 | 0.099 |
| rectilinear | 2.00 | 6887 | 3.499 | 0.199 |
| rectilinear | 3.15 | 10257 | 8.078 | 0.728 |

| Model | Relative energy drift (3.2 orbits) | Should be conserved |
|---|---:|---:|
| two_body | 3.27e-12 | True |
| j2 | 3.21e-12 | True |
| j2_drag | 1.57e-06 | False |

## Appendix — Convergence and failure modes (Step 5)

| method | cases | failed | converged_pct | scp_runs_mean | iters_per_case_mean | iters_per_run_median | iters_per_run_max | hit_max_iters | solver_retries | failed_scp_runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Convex (no KOZ) | 360 | 0 | 100 | 0 | 0 | – | 0 | 0 | 0 | 0 |
| SCP, fixed slots, Sat-2 burns | 360 | 0 | 100 | 0.4111 | 1.378 | 2 | 15 | 0 | 0 | 0 |
| SCP + re-slotting | 360 | 0 | 100 | 0.4694 | 1.661 | 2 | 15 | 0 | 0 | 0 |

## Appendix — Solver comparison (Step 5)

| solver | method | cases | solved_pct | koz_ok_pct | t_median_s | t_p95_s | dv_rel_diff_median_pct | dv_rel_diff_max_pct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLARABEL | Convex (no KOZ) | 30 | 100 | – | 0.02276 | 0.02616 | 0 | 0 |
| CLARABEL | SCP, fixed slots, Sat-2 burns | 30 | 100 | 100 | 0.1947 | 1.119 | 0 | 0 |
| CLARABEL | SCP + re-slotting | 30 | 100 | 100 | 0.2688 | 3.565 | 0 | 0 |
| CLARABEL | Single convex solve | 30 | 100 | – | 0.004908 | 0.005593 | – | – |
| ECOS | Convex (no KOZ) | 30 | 100 | – | 0.02554 | 0.02846 | -2.182e-09 | 0.0002197 |
| ECOS | SCP, fixed slots, Sat-2 burns | 30 | 50 | 50 | 0.1826 | 0.5183 | -1.978e-09 | 2.843e-06 |
| ECOS | SCP + re-slotting | 30 | 90 | 90 | 0.2666 | 2.509 | 8.911e-10 | 103.9 |
| ECOS | Single convex solve | 30 | 100 | – | 0.004576 | 0.005116 | – | – |
| SCS | Convex (no KOZ) | 30 | 100 | – | 0.3015 | 1.382 | 1.305 | 15.32 |
| SCS | SCP, fixed slots, Sat-2 burns | 30 | 100 | 100 | 12.04 | 45.86 | 11.55 | 61.33 |
| SCS | Single convex solve | 30 | 100 | – | 0.008807 | 0.02097 | – | – |

## Appendix — Feasibility vs budget (Step 5)

| target | method | p95_s | max_s | fits: initial plan, delay 0.1 orbit | fits: initial plan, delay 0.25 orbit | fits: initial plan, delay 0.5 orbit | fits: initial plan, delay 0.75 orbit | fits: initial plan, delay 1 orbit | fits: closed-loop re-solve (per burn node) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Laptop | Convex (no KOZ) | 0.02679 | 0.02839 | True | True | True | True | True | True |
| Laptop | SCP, fixed slots, Sat-2 burns | 1.663 | 4.819 | True | True | True | True | True | True |
| Laptop | SCP + re-slotting | 1.968 | 6.829 | True | True | True | True | True | True |
| Raspberry Pi 5 (Cortex-A76) | Convex (no KOZ) | 0.1206 | 0.1278 | True | True | True | True | True | True |
| Raspberry Pi 5 (Cortex-A76) | SCP, fixed slots, Sat-2 burns | 7.482 | 21.68 | True | True | True | True | True | True |
| Raspberry Pi 5 (Cortex-A76) | SCP + re-slotting | 8.855 | 30.73 | True | True | True | True | True | True |
| Raspberry Pi 4 (Cortex-A72) | Convex (no KOZ) | 0.3215 | 0.3407 | True | True | True | True | True | True |
| Raspberry Pi 4 (Cortex-A72) | SCP, fixed slots, Sat-2 burns | 19.95 | 57.82 | False | True | True | True | True | False |
| Raspberry Pi 4 (Cortex-A72) | SCP + re-slotting | 23.61 | 81.94 | False | True | True | True | True | False |
