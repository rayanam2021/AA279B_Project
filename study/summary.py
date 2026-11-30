"""Build results/SUMMARY.md from the step outputs (every number is read from results/)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load
from .methods import LABELS


def _r(p: Path):
    return pd.read_csv(p) if p.exists() else None


def f(x, fmt=".3f"):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, fmt)


def md_table(rows: list[list], head: list[str]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main(argv=None):
    cfg = load()
    R = cfg["paths"]["results"]
    root = cfg["paths"]["root"]
    s1, s2, s3, s4, s5 = (R / f"step{k}" for k in range(1, 6))

    m1 = _r(s1 / "metrics_table.csv").set_index("method")
    bnb = json.loads((s1 / "bnb_stats.json").read_text())
    rec = _r(s1 / "reconciliation.csv")
    lvf = _r(s1 / "legacy_vs_fresh.csv")
    bug = _r(s1 / "bugfix_effects.csv")
    cases = _r(s1 / "cases.csv")
    o2 = _r(s2 / "objective_table.csv")
    v3 = _r(s3 / "validation_table.csv")
    stm = _r(s3 / "sanity_cw_vs_two_body.csv")
    en = _r(s3 / "sanity_energy.csv")
    r4 = _r(s4 / "robustness_table.csv")
    t5 = _r(s5 / "timing_table.csv")
    c5 = _r(s5 / "convergence_table.csv")
    sc5 = _r(s5 / "solver_comparison.csv")
    fe5 = _r(s5 / "feasibility.csv")

    N = int(m1.loc["convex", "n_cases"])
    n_grid = len(cases)
    L = []
    A = L.append
    A("# Musical Chairs — interview extension: summary")
    A("")
    A("Every number below is read from `results/` by `python -m study.summary`. Regenerate everything "
      "with `.venv/bin/python -m study.run_all` (parameters and seed: `config/study.toml`). "
      f"Case set: {n_grid}-case grid (θ {cfg['sweep']['theta_deg'][0]}–{cfg['sweep']['theta_deg'][-1]}°, "
      f"{len(cfg['sweep']['dv_mag_m_s'])} magnitudes, {len(cfg['sweep']['delay_orbits'])} delays), minus the "
      f"{n_grid - N} cases where the hit satellite is already inside a keep-out at t_delay → **N = {N}** for every "
      "sweep metric. KOZ violation = minimum pairwise separation < 200 m during [t_delay, tf].")
    A("")

    # ---------------- key numbers
    A("## Key numbers (slide-ready)")
    A("")
    rows = []
    for m in ["cw", "convex", "scp_sat2", "scp_all", "scp_reslot"]:
        r = m1.loc[m]
        rows.append([LABELS[m], f(r.dv_mean, ".3f"), f(r.dv_median, ".3f"), f(r.dv_p95, ".3f"),
                     f(r.dv_mean_vs_ref_pct, "+.1f") + "%", f(r.koz_viol_fine_pct, ".1f") + "%",
                     f(r.converged_pct, ".0f") + "%"])
    A("**Step 1 — consistent metrics (CW, N = %d)**" % N)
    A("")
    A(md_table(rows, ["Method", "Mean ΔV [m/s]", "Median ΔV [m/s]", "P95 ΔV [m/s]", "Mean vs convex",
                      "KOZ violated", "Converged"]))
    A("")
    A(f"Branch and bound: {bnb['explored_mean']:.2f} of {bnb['n_factorial']} assignments evaluated per case "
      f"(**pruning rate {bnb['pruning_rate_mean_pct']:.0f}%**), {bnb['scp_solves_mean']:.2f} full SCP solves per case "
      f"({bnb['scp_pruning_rate_mean_pct']:.0f}% of SCP solves avoided); same optimum as brute force in all "
      f"{bnb.get('brute_cases', '–')} cases (max difference {100 * bnb.get('max_rel_diff', np.nan):.3f}%, "
      f"solver tolerance), {bnb.get('time_brute_total_s', np.nan) / bnb.get('time_bnb_total_s', np.nan):.1f}× less compute.")
    A("")
    if o2 is not None:
        g = o2.set_index(["method", "variant"])
        rows = []
        for m in ["scp_all", "scp_reslot"]:
            for v in ["sum", "hybrid_0.5", "hybrid_1", "hybrid_2", "minmax"]:
                if (m, v) in g.index:
                    r = g.loc[(m, v)]
                    rows.append([LABELS[m], v.replace("_", " λ="), f(r.total_mean), f(r.maxsat_mean), f(r.maxsat_p95),
                                 f(r.maxsat_worst), f(r.spread_mean), f(r.koz_viol_pct, ".1f") + "%",
                                 f(r.converged_pct, ".0f") + "%"])
        A("**Step 2 — objectives (CW, N = %d)**" % N)
        A("")
        A(md_table(rows, ["Method", "Objective", "Total ΔV mean", "Max-sat ΔV mean", "Max-sat ΔV P95",
                          "Max-sat ΔV worst", "Spread mean", "KOZ violated", "Converged"]))
        A("")
    if v3 is not None:
        rows = []
        vv = v3[v3.variant == "sum"]
        for m in ["cw", "convex", "scp_sat2", "scp_reslot"]:
            for mod in ["CW", "Two-body", "Two-body + J2", "J2 + drag"]:
                r = vv[(vv.method == m) & (vv.model == mod)]
                if len(r):
                    r = r.iloc[0]
                    rows.append([LABELS[m], mod, f(r.pos_err_mean, ".2f"), f(r.pos_err_p95, ".2f"),
                                 f(1e3 * r.vel_err_mean, ".2f"), f(r.koz_dense_pct, ".1f") + "%",
                                 f(r.koz_deep_pct, ".1f") + "%", f(r.min_sep_min, ".1f"), int(r.between_nodes)])
        A("**Step 3 — open-loop execution of the CW plans in nonlinear dynamics (N = %d each)**" % N)
        A("")
        A(md_table(rows, ["Plan", "Dynamics", "Slot pos. err mean [m]", "P95 [m]", "Slot vel. err mean [mm/s]",
                          "KOZ violated (1 s)", "Sep. < 195 m", "Min sep. [m]", "Between-node-only viol."]))
        A("")
    if r4 is not None:
        rows = []
        for r in r4.itertuples():
            rows.append([r.truth, LABELS[r.method], r.mode, int(r.runs), f(r.p_koz_viol, ".1f") + "%",
                         f(r.p_koz_viol_10pct, ".1f") + "%", f(r.pos_err_mean, ".1f"), f(r.pos_err_p95, ".1f"),
                         f(r.vel_err_mean, ".2f"), f(r.dv_overhead_mean, "+.0f") + "%", f(r.resolve_fail_pct, ".1f") + "%"])
        A("**Step 4 — Monte Carlo with navigation + execution errors**")
        A("")
        A(md_table(rows, ["Truth", "Method", "Mode", "Runs", "P(KOZ viol.)", "P(sep < 180 m)",
                          "Slot pos. err mean [m]", "P95 [m]", "Slot vel. err mean [mm/s]",
                          "ΔV overhead vs nominal", "Re-solve failures"]))
        A("")
    if t5 is not None:
        rows = [[r.item, int(r.n), f(r.median, ".3f"), f(r.p95, ".3f"), f(r.max, ".3f")] for r in t5.itertuples()]
        A("**Step 5 — solve times on the laptop (single thread) [s]**")
        A("")
        A(md_table(rows, ["Quantity", "N", "Median", "P95", "Max"]))
        A("")

    # ---------------- step paragraphs (filled by the author narrative file if present)
    narr = root / "docs" / "summary_narrative.md"
    if narr.exists():
        A(narr.read_text().strip())
        A("")

    # ---------------- reconciliation
    A("## Appendix A — where the original slide numbers came from")
    A("")
    if rec is not None:
        A(md_table(rec.values.tolist(), list(rec.columns)))
        A("")
    if lvf is not None:
        A("Fresh re-run vs the legacy CSVs (same code, same settings):")
        A("")
        A(md_table(lvf.values.tolist(), list(lvf.columns)))
        A("")
    if bug is not None:
        A("## Appendix B — measured effect of bug fix B3 (`polish_scp`)")
        A("")
        A(md_table([[c] + [f(x, ".4g") if isinstance(x, float) else x for x in bug[c]] for c in bug.columns if c != "method"],
                   ["Quantity"] + list(bug.method)))
        A("")
    if stm is not None and en is not None:
        A("## Appendix C — Step 3 sanity checks")
        A("")
        g = stm.groupby(["coords", "orbits"])[["sep_cw_m", "pos_err_m", "vel_err_m_s"]].max().reset_index()
        A("Free drift after the disturbance, nonlinear two-body vs CW STM (worst over magnitudes, θ ∈ {0°, 90°}):")
        A("")
        A(md_table([[r.coords, f(r.orbits, ".2f"), f(r.sep_cw_m, ".0f"), f(r.pos_err_m, ".3f"), f(1e3 * r.vel_err_m_s, ".3f")]
                    for r in g.itertuples()], ["Coordinates", "Orbits", "Separation [m]", "Pos. error [m]", "Vel. error [mm/s]"]))
        A("")
        A(md_table([[r.model, f(r.rel_energy_drift, ".2e"), r.conserved_expected] for r in en.itertuples()],
                   ["Model", "Relative energy drift (3.2 orbits)", "Should be conserved"]))
        A("")
    for name, df in (("Convergence and failure modes (Step 5)", c5), ("Solver comparison (Step 5)", sc5),
                     ("Feasibility vs budget (Step 5)", fe5)):
        if df is not None:
            A(f"## Appendix — {name}")
            A("")
            A(md_table([[f(x, ".4g") if isinstance(x, float) else x for x in r] for r in df.values.tolist()],
                       list(df.columns)))
            A("")
    (R / "SUMMARY.md").write_text("\n".join(L))
    print(f"wrote {R / 'SUMMARY.md'} ({len(L)} lines)")


if __name__ == "__main__":
    main()
