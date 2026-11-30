"""Step 5: onboard feasibility — solve-time distributions, convergence, failure modes.

Runs every planner SERIALLY (one process, idle machine) so wall-clock times are
representative. Measures:
    single convex solve       one minimum-fuel SOCP (wall incl. CVXPY compile, and solver-only)
    SCP iteration             one SCP subproblem (wall, solver-only)
    SCP total / B&B total     full plan_recovery for scp_sat2 / scp_reslot
Then compares CLARABEL with [step5].alt_solvers on the Step 4 case subset, and
exports the Raspberry Pi benchmark case set (bench/cases.json).

Outputs in results/step5/.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import platform
import time
import warnings

import numpy as np
import pandas as pd

from cwsim.scp import _solve_convex_transfer, _states_at_delay

from . import plotstyle as ps
from .config import load, results_dir, scp_config
from .methods import LABELS, plan as make_plan
from .metrics import to_markdown
from .scenario import Case, build_case, valid_cases

warnings.filterwarnings("ignore", message="Solution may be inaccurate")
KEYS = ["theta_deg", "dv_mag", "delay_orbits"]


def time_case(cfg, method: str, case: Case, solver: str | None = None) -> tuple[dict, list[dict]]:
    SOLVER_OPTS = {"SCS": {"eps_abs": 1e-6, "eps_rel": 1e-6, "max_iters": 50000, "time_limit_secs": 60}}
    over = {} if solver is None else dict(solver=solver, retry=(), solver_opts=SOLVER_OPTS.get(solver, {}))
    scfg = scp_config(cfg, **over)
    chief, sats, td, tf = build_case(cfg, case)
    p_name = cfg["scenario"]["perturbed"]
    row = dict(method=method, solver=scfg.solver, theta_deg=case.theta_deg, dv_mag=case.dv_mag,
               delay_orbits=case.delay_orbits, t_delay_s=td)
    iters = []
    t0 = time.perf_counter()
    try:
        pl = make_plan(method, chief, sats, td, tf, scfg, p_name)
        row.update(status="ok", t_plan_s=time.perf_counter() - t0, total_dv=pl.total_dv,
                   converged=pl.converged, min_sep=pl.min_sep_recovery,
                   koz_ok=pl.min_sep_recovery >= cfg["planner"]["d_min"])
        s = pl.search or {}
        row.update(t_bound_s=s.get("t_bound_s", np.nan), n_scp_runs=s.get("n_scp_solves", 0),
                   n_explored=s.get("n_explored", 0), scp_iters=int(sum(s.get("scp_iters", []))),
                   max_iters_per_run=max(s.get("scp_iters", [0]) or [0]),
                   hit_max_iters=any(k >= cfg["planner"]["max_iters"] for k in s.get("scp_iters", [])),
                   n_failed_runs=s.get("n_failed", 0), solver_retries=s.get("solver_retries", 0),
                   failures=";".join(s.get("failures", [])),
                   scp_wall_s=float(sum(s.get("scp_iter_times_s", []))),
                   scp_solver_s=float(sum(s.get("scp_solver_times_s", []))))
        for w, sv in zip(s.get("scp_iter_times_s", []),
                         s.get("scp_solver_times_s", []) + [np.nan] * len(s.get("scp_iter_times_s", []))):
            iters.append(dict(method=method, solver=scfg.solver, theta_deg=case.theta_deg, dv_mag=case.dv_mag,
                              delay_orbits=case.delay_orbits, iter_wall_s=w, iter_solver_s=sv))
    except Exception as exc:
        row.update(status=f"error: {type(exc).__name__}: {exc}"[:200], t_plan_s=time.perf_counter() - t0)
    return row, iters


def time_single_convex(cfg, case: Case, solver: str = "CLARABEL") -> dict:
    chief, sats, td, tf = build_case(cfg, case)
    n = chief.mean_motion
    i = [s.name for s in sats].index(cfg["scenario"]["perturbed"])
    x = _states_at_delay(n, sats, td)[i]
    h = tf - td
    n_steps = max(2, int(round(h / cfg["planner"]["dt"])))
    st = {}
    t0 = time.perf_counter()
    dv, status = _solve_convex_transfer(n, x, sats[i].x0, h, n_steps, solver=solver, stats=st)
    return dict(theta_deg=case.theta_deg, dv_mag=case.dv_mag, delay_orbits=case.delay_orbits, solver=solver,
                wall_s=time.perf_counter() - t0, solver_s=st.get("solver_time_s", np.nan), status=status,
                n_vars=3 * (n_steps + 1))


def dist(x) -> dict:
    x = pd.Series(x).dropna()
    return dict(n=len(x), median=x.median(), p95=x.quantile(.95), max=x.max())


def fig_hist(tc: pd.DataFrame, sc: pd.DataFrame, it: pd.DataFrame, budget_node: float, out):
    fig, ax = ps.new_fig("Planner solve times on the laptop (single thread)",
                         "Histogram over the sweep; dashed = closed-loop re-solve budget")
    series = [("Single convex solve", sc.wall_s, ps.MUTED),
              ("SCP iteration", it.iter_wall_s, ps.CAT[6]),
              (LABELS["scp_sat2"], tc[tc.method == "scp_sat2"].t_plan_s, ps.METHOD_COLORS["scp_sat2"]),
              (LABELS["scp_reslot"] + " (full B&B)", tc[tc.method == "scp_reslot"].t_plan_s, ps.METHOD_COLORS["scp_reslot"])]
    allx = pd.concat([s for _, s, _ in series]).dropna()
    bins = np.logspace(np.log10(max(allx.min(), 1e-3)) - 0.1, np.log10(allx.max()) + 0.1, 45)
    for lbl, x, c in series:
        ax.hist(x.dropna(), bins=bins, histtype="step", lw=2, color=c, label=lbl)
    ax.axvline(budget_node, color=ps.INK, ls=(0, (5, 3)), lw=1.5)
    ax.set_xscale("log")
    ax.set_xlabel("Wall-clock time [s]")
    ax.set_ylabel("Count [–]")
    ax.legend(loc="upper right", fontsize=9)
    return ps.save(fig, out)


def export_bench_cases(cfg, tc: pd.DataFrame, n: int) -> list[dict]:
    """Representative cases: spread over delay and SCP difficulty (B&B time quantiles)."""
    d = tc[(tc.method == "scp_reslot") & tc.status.eq("ok")].sort_values("t_plan_s").reset_index(drop=True)
    idx = np.unique(np.linspace(0, len(d) - 1, n).round().astype(int))
    cases = d.loc[idx, KEYS].to_dict("records")
    root = cfg["paths"]["root"]
    payload = dict(note="Representative cases (spread over SCP + re-slotting solve-time quantiles) "
                        "for bench/pi_benchmark.py. Generated by study/step5.py.",
                   scenario=cfg["scenario"], planner=cfg["planner"], cases=cases,
                   methods=cfg["step5"]["methods"], repeats=cfg["step5"]["bench_repeats"])
    (root / "bench" / "cases.json").write_text(json.dumps(payload, indent=2))
    return cases


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args(argv)
    cfg = load(args.config)
    out = results_dir(cfg, "step5")
    s5 = cfg["step5"]
    kept, _ = valid_cases(cfg)
    from tqdm import tqdm

    if args.reuse and (out / "timing_cases.csv").exists():
        tc = pd.read_csv(out / "timing_cases.csv")
        it = pd.read_csv(out / "timing_iterations.csv")
        sc = pd.read_csv(out / "timing_single_convex.csv")
    else:
        rows, iters, sc = [], [], []
        for c in tqdm(kept, desc="single convex"):
            sc.append(time_single_convex(cfg, c))
        for m in s5["methods"]:
            for c in tqdm(kept, desc=m):
                r, i = time_case(cfg, m, c)
                rows.append(r)
                iters += i
        tc, it, sc = pd.DataFrame(rows), pd.DataFrame(iters), pd.DataFrame(sc)
        tc.to_csv(out / "timing_cases.csv", index=False)
        it.to_csv(out / "timing_iterations.csv", index=False)
        sc.to_csv(out / "timing_single_convex.csv", index=False)

    # ---- solver comparison on the Step 4 subset
    sub_path = cfg["paths"]["results"] / "step4" / "mc_cases.csv"
    sub = pd.read_csv(sub_path) if sub_path.exists() else pd.DataFrame([c.__dict__ for c in kept[::12]])
    sub_cases = [Case(r.theta_deg, r.dv_mag, r.delay_orbits) for r in sub.itertuples()]
    cmp_path = out / "solver_comparison_cases.csv"
    if args.reuse and cmp_path.exists():
        cmp = pd.read_csv(cmp_path)
    else:
        crow = []
        for solver in ["CLARABEL"] + s5["alt_solvers"]:
            for m in s5["methods"]:
                if f"{solver}:{m}" in s5.get("alt_skip", []):
                    continue
                for c in tqdm(sub_cases, desc=f"{solver}:{m}"):
                    crow.append(time_case(cfg, m, c, solver=solver)[0])
            for c in sub_cases:
                r = time_single_convex(cfg, c, solver)
                crow.append(dict(method="single_convex", solver=solver, theta_deg=c.theta_deg, dv_mag=c.dv_mag,
                                 delay_orbits=c.delay_orbits, status="ok" if r["status"].startswith("optimal") else r["status"],
                                 t_plan_s=r["wall_s"], scp_solver_s=r["solver_s"]))
        cmp = pd.DataFrame(crow)
        cmp.to_csv(cmp_path, index=False)

    # ---- tables
    budget_node = s5["budget_frac_of_node"] * cfg["planner"]["dt"]
    T = cfg["paths"]  # noqa: F841
    rows = []
    rows.append(dict(item="Single convex solve (wall)", **dist(sc.wall_s)))
    rows.append(dict(item="Single convex solve (solver only)", **dist(sc.solver_s)))
    rows.append(dict(item="SCP iteration (wall)", **dist(it.iter_wall_s)))
    rows.append(dict(item="SCP iteration (solver only)", **dist(it.iter_solver_s)))
    for m in s5["methods"]:
        g = tc[(tc.method == m) & tc.status.eq("ok")]
        rows.append(dict(item=f"{LABELS[m]} — full plan (wall)", **dist(g.t_plan_s)))
        if m != "convex":
            rows.append(dict(item=f"{LABELS[m]} — SCP time per case, solver only", **dist(g.scp_solver_s)))
    timing = pd.DataFrame(rows)
    timing.to_csv(out / "timing_table.csv", index=False)

    conv = []
    for m in s5["methods"]:
        g = tc[tc.method == m]
        ok = g.status.eq("ok")
        conv.append(dict(method=LABELS[m], cases=len(g), failed=int((~ok).sum()),
                         converged_pct=100 * (ok & g.converged.fillna(False).astype(bool)).mean(),
                         scp_runs_mean=g.n_scp_runs.mean(), iters_per_case_mean=g.scp_iters.mean(),
                         iters_per_run_median=(g.scp_iters / g.n_scp_runs.replace(0, np.nan)).median(),
                         iters_per_run_max=g.max_iters_per_run.max(),
                         hit_max_iters=int(g.hit_max_iters.fillna(False).astype(bool).sum()),
                         solver_retries=int(g.solver_retries.fillna(0).sum()),
                         failed_scp_runs=int(g.n_failed_runs.fillna(0).sum())))
    conv = pd.DataFrame(conv)
    conv.to_csv(out / "convergence_table.csv", index=False)

    # solver comparison summary: quality vs CLARABEL on identical cases
    base = cmp[cmp.solver == "CLARABEL"].set_index(["method"] + KEYS)
    srows = []
    for (solver, m), g in cmp.groupby(["solver", "method"], sort=False):
        g = g.set_index(["method"] + KEYS)
        ok = g.status.eq("ok")
        j = g[ok].join(base[["total_dv"]], rsuffix="_ref", how="inner") if "total_dv" in g else None
        srows.append(dict(solver=solver, method=LABELS.get(m, "Single convex solve"), cases=len(g),
                          solved_pct=100 * ok.mean(),
                          koz_ok_pct=100 * g.koz_ok.fillna(False).astype(bool).mean() if m in ("scp_sat2", "scp_reslot") else np.nan,
                          t_median_s=g.t_plan_s.median(), t_p95_s=g.t_plan_s.quantile(.95),
                          dv_rel_diff_median_pct=(100 * (j.total_dv / j.total_dv_ref - 1)).median() if j is not None and len(j) else np.nan,
                          dv_rel_diff_max_pct=(100 * (j.total_dv / j.total_dv_ref - 1)).abs().max() if j is not None and len(j) else np.nan))
    scmp = pd.DataFrame(srows)
    scmp.to_csv(out / "solver_comparison.csv", index=False)

    # budgets
    T_orb = build_case(cfg, Case(0, 0, 1.0))[0].period
    budgets = {f"initial plan, delay {d:g} orbit": s5["budget_frac_of_delay"] * d * T_orb
               for d in cfg["sweep"]["delay_orbits"]}
    budgets["closed-loop re-solve (per burn node)"] = budget_node
    worst = {m: float(tc[(tc.method == m) & tc.status.eq("ok")].t_plan_s.max()) for m in s5["methods"]}
    p95 = {m: float(tc[(tc.method == m) & tc.status.eq("ok")].t_plan_s.quantile(.95)) for m in s5["methods"]}
    verdict = []
    for target, k in [("Laptop", 1.0)] + list(s5["slowdown"].items()):
        for m in s5["methods"]:
            verdict.append(dict(target=target, method=LABELS[m], p95_s=k * p95[m], max_s=k * worst[m],
                                **{f"fits: {b}": bool(k * worst[m] <= v) for b, v in budgets.items()}))
    verdict = pd.DataFrame(verdict)
    verdict.to_csv(out / "feasibility.csv", index=False)

    figs = [fig_hist(tc, sc, it, budget_node, out / "fig_solve_time_hist.png")]
    bench = export_bench_cases(cfg, tc, s5["bench_cases"])
    host = dict(machine=platform.machine(), processor=platform.processor(), python=platform.python_version(),
                system=platform.platform())
    (out / "host.json").write_text(json.dumps(host, indent=2))

    fmt_t = {"n": "d", "median": ".4f", "p95": ".4f", "max": ".4f"}
    rep = ["# Step 5 — onboard feasibility", "",
           f"Host: {host['system']} ({host['machine']}), Python {host['python']}; planners run serially, "
           "one thread (OMP/BLAS = 1).", "", "## Solve times [s]", "",
           to_markdown(timing, {"item": "Quantity", "n": "N", "median": "Median", "p95": "P95", "max": "Max"}, fmt_t), "",
           "## Convergence and failure modes", "", to_markdown(conv, {c: c for c in conv.columns},
                                                                 {"converged_pct": ".1f", "scp_runs_mean": ".2f",
                                                                  "iters_per_case_mean": ".2f", "iters_per_run_median": ".1f"}), "",
           "## Solver comparison (Step 4 case subset)", "",
           to_markdown(scmp, {c: c for c in scmp.columns}, {"solved_pct": ".1f", "koz_ok_pct": ".1f", "t_median_s": ".4f",
                                                            "t_p95_s": ".4f", "dv_rel_diff_median_pct": "+.4f",
                                                            "dv_rel_diff_max_pct": ".4f", "cases": "d"}), "",
           "## Time budgets [s]", "", "```json", json.dumps(budgets, indent=2), "```", "",
           "## Feasibility (worst case vs budget; embedded = laptop × slowdown)", "",
           to_markdown(verdict, {c: c for c in verdict.columns}, {"p95_s": ".3f", "max_s": ".3f"}), "",
           f"Benchmark cases exported: {len(bench)} → `bench/cases.json`.", "",
           "## Figures", "", *[f"- `{p.relative_to(cfg['paths']['root'])}`" for p in figs], ""]
    (out / "step5_report.md").write_text("\n".join(rep))
    print("\n".join(rep))
    return dict(timing=timing, conv=conv, scmp=scmp, verdict=verdict)


if __name__ == "__main__":
    main()
