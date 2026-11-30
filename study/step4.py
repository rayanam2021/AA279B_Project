"""Step 4: robustness Monte Carlo, open loop vs closed loop (shrinking-horizon MPC).

Truth: the Step 3 nonlinear model (two-body + J2 by default). Error sources:
navigation (per-axis Gaussian on each satellite's LVLH relative state) and burn
execution (Gaussian magnitude scale + pointing error on two perpendicular axes).

    open    at t_delay estimate the state, solve once, execute every burn of
            that plan (with execution errors) without further updates
    closed  same first solve; then at each burn epoch of that first plan
            re-estimate, re-solve the remaining [t, tf] problem with the same
            method, execute only the burn at t. A failed re-solve keeps the
            previous plan. The epoch at tf applies a velocity-matching burn.

Both modes share the RNG stream per (case, method, run), so runs are paired.

Case subset: strata = reaction delay x (convex plan violates the keep-out or
not); n_cases / n_strata cases drawn per stratum with the master seed, plus
[step4].include_case.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import functools
import itertools
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from cwsim import Satellite
from cwsim.frames import deputy_local_dcm, lvlh_dcm
from cwsim.nonlinear import phased_state, propagate, propagate_lvlh_burns, Trajectory

from . import plotstyle as ps
from .config import load, results_dir, scp_config
from .methods import LABELS, plan as make_plan
from .metrics import to_markdown
from .scenario import Case, build_case, chief_orbit, disturbance, valid_cases
from .step3 import _reference, models, rel_state

warnings.filterwarnings("ignore", message="Solution may be inaccurate")
KEYS = ["theta_deg", "dv_mag", "delay_orbits"]


# ------------------------------ case subset ------------------------------
def select_cases(cfg) -> pd.DataFrame:
    s4 = cfg["step4"]
    conv = pd.read_csv(cfg["paths"]["results"] / "step1" / "sweep_convex.csv")
    resl = pd.read_csv(cfg["paths"]["results"] / "step1" / "sweep_scp_reslot.csv")
    df = conv[KEYS + ["koz_viol_fine"]].merge(resl[KEYS + ["reslotted"]], on=KEYS)
    rng = np.random.default_rng(cfg["meta"]["seed"])
    strata = list(df.groupby(["delay_orbits", "koz_viol_fine"]))
    per = max(1, s4["n_cases"] // len(strata))
    picks = []
    inc = tuple(map(float, s4.get("include_case", [])))
    for (d, b), g in strata:
        idx = list(rng.choice(g.index.to_numpy(), size=min(per, len(g)), replace=False))
        key_match = g[(g.theta_deg == inc[0]) & (g.dv_mag == inc[1]) & (g.delay_orbits == inc[2])] if inc else g.iloc[:0]
        if len(key_match) and key_match.index[0] not in idx:
            idx[-1] = key_match.index[0]
        picks += idx
    sub = df.loc[sorted(picks)].reset_index(drop=True)
    return sub


# ------------------------------ error models ------------------------------
def nav_estimate(rng, x_rel: np.ndarray, s4: dict) -> np.ndarray:
    return x_rel + np.r_[rng.normal(0, s4["nav_sigma_pos_m"], 3), rng.normal(0, s4["nav_sigma_vel_m_s"], 3)]


def execute(rng, dv: np.ndarray, s4: dict) -> np.ndarray:
    dv = np.asarray(dv, float)
    m = np.linalg.norm(dv)
    a = rng.normal(0, 1, 3)  # draw regardless of m so streams stay aligned
    if m == 0:
        return dv
    u = dv / m
    e1 = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    sp = np.radians(s4["exec_sigma_point_deg"])
    d = u + sp * a[0] * e1 + sp * a[1] * e2
    return m * (1 + s4["exec_sigma_mag"] * a[2]) * d / np.linalg.norm(d)


# ------------------------------ truth helpers ------------------------------
def _cfg_key(cfg):
    return json.dumps({k: v for k, v in cfg.items() if k != "paths"}, sort_keys=True, default=str)


@functools.lru_cache(maxsize=64)
def _truth_at_delay(cfg_key: str, case: Case):
    """Satellite trajectories over [0, t_delay] (disturbance only) in the truth model."""
    cfg = json.loads(cfg_key)
    cfg["paths"] = {}
    mname = cfg["step4"]["truth_model"]
    model = models(cfg)[mname]
    chief, sats, td, tf = build_case(cfg, case)
    t_end = (max(cfg["sweep"]["delay_orbits"]) + cfg["scenario"]["recovery_orbits"]) * chief.period + 10
    chief_tr, slot_tr = _reference(cfg_key, mname, t_end)
    yc0 = chief_tr(0.0)[0]
    trs = []
    for s in sats:
        y0 = phased_state(yc0[:3], yc0[3:], s.x0[1])
        bl = [(0.0, disturbance(case))] if s.name == cfg["scenario"]["perturbed"] else []
        trs.append(propagate_lvlh_burns(model, y0, 0.0, td, bl, chief_tr, cfg["step3"]["burn_frame"]))
    return trs, chief_tr, slot_tr


def _rel(cfg, model, chief_tr, y, t):
    return rel_state(cfg, model, y, chief_tr(t)[0])


def _burn_dcm(cfg, y, yc):
    if cfg["step3"]["burn_frame"] == "deputy":
        return deputy_local_dcm(y[:3], yc[:3], yc[3:])
    return lvlh_dcm(yc[:3], yc[3:])


def replan(cfg, method, est, t, tf, slot_targets, names):
    chief = chief_orbit(cfg)
    sats = [Satellite(nm, x0=np.asarray(x, float)) for nm, x in zip(names, est)]
    p = make_plan(method, chief, sats, 0.0, tf - t, scp_config(cfg), cfg["scenario"]["perturbed"],
                  slots=slot_targets)
    burns = {nm: [(t + tb, np.asarray(dv)) for tb, dv in b] for nm, b in p.burns.items()}
    safe = p.min_sep_recovery >= cfg["planner"]["d_min"] or method == "convex"
    ok = bool(p.converged and safe)
    reason = "" if ok else ("not_converged" if not p.converged else "unsafe_plan")
    return burns, tuple(p.assignment), p.total_dv, ok, reason


# ------------------------------ one Monte Carlo run ------------------------------
def run_one(cfg, case: Case, method: str, mode: str, run: int, case_idx: int, nominal_dv: float) -> dict:
    s4 = cfg["step4"]
    truth = s4["truth_model"]
    key = _cfg_key(cfg)
    model = models(cfg)[s4["truth_model"]]
    chief, sats, td, tf = build_case(cfg, case)
    names = [s.name for s in sats]
    pre, chief_tr, slot_tr = _truth_at_delay(key, case)
    m_idx = cfg["step4"]["methods"].index(method)
    rng = np.random.default_rng([cfg["meta"]["seed"], case_idx, m_idx, run])

    # planner's terminal targets (chief LVLH at tf)
    if s4["slot_target"] == "reference":
        yc = chief_tr(tf)[0]
        targets = [rel_state(cfg, model, st(tf)[0], yc) for st in slot_tr]
    else:
        targets = [s.x0.copy() for s in sats]

    segs = [list(tr.segments) for tr in pre]
    y = [tr(td)[0] for tr in pre]
    t = td
    n_solve = n_fail = 0
    t_solve = []
    reasons = []
    executed_dv = 0.0

    def estimate(tt):
        return [nav_estimate(rng, _rel(cfg, model, chief_tr, yi, tt), s4) for yi in y]

    def solve(tt):
        nonlocal n_solve, n_fail
        t0 = time.perf_counter()
        n_solve += 1
        try:
            out = replan(cfg, method, estimate(tt), tt, tf, targets, names)
        except Exception as exc:
            out = None
            reasons.append(f"exception:{type(exc).__name__}")
        t_solve.append(time.perf_counter() - t0)
        if out is not None and not out[3]:
            reasons.append(out[4])
        if out is None or not out[3]:
            n_fail += 1
        return out

    first = solve(t)
    if first is None:  # nothing to execute: count as failure and coast
        burns, assign = {nm: [] for nm in names}, tuple(range(len(names)))
    else:
        burns, assign = first[0], first[1]
    max_solves = s4["max_resolves"]
    done_at = -np.inf  # time of the last executed epoch (burns at <= done_at are spent)
    while True:
        upcoming = sorted({tb for b in burns.values() for tb, dv in b
                           if tb > done_at + 1e-6 and tb <= tf + 1e-6 and np.linalg.norm(dv) > 0})
        if not upcoming:
            break
        te = upcoming[0]
        if te > t + 1e-6:  # coast to the next burn
            for i in range(len(y)):
                tr = propagate(model, y[i], t, te)
                segs[i] += tr.segments
                y[i] = tr(te)[0]
            t = te
            if mode == "closed" and n_solve < max_solves:
                if tf - t < 1.0:   # terminal epoch: velocity matching on the estimate
                    est = estimate(t)
                    burns = {nm: ([(t, targets[assign[i]][3:] - est[i][3:])]
                                  if any(abs(tb - t) < 1e-3 for tb, _ in burns[nm]) else [])
                             for i, nm in enumerate(names)}
                else:
                    new = solve(t)
                    if new is not None and new[3]:
                        burns, assign = new[0], new[1]
                        continue  # the new plan may defer its first burn: re-evaluate
        yc = chief_tr(t)[0]
        for i, nm in enumerate(names):
            for tb, dv in burns[nm]:
                if abs(tb - t) < 1e-3 and np.linalg.norm(dv) > 0:
                    dv_x = execute(rng, dv, s4)
                    executed_dv += float(np.linalg.norm(dv_x))
                    y[i] = y[i].copy()
                    y[i][3:] += _burn_dcm(cfg, y[i], yc) @ dv_x
        done_at = t
    if tf + 1e-6 > t:
        for i in range(len(y)):
            tr = propagate(model, y[i], t, tf + 1e-6)
            segs[i] += tr.segments
            y[i] = tr(tf + 1e-6)[0]

    trajs = [Trajectory(sg) for sg in segs]
    dt = cfg["step3"]["dense_dt_s"]
    tt = np.arange(td, tf + dt / 2, dt)
    pos = [tr(tt)[:, :3] for tr in trajs]
    min_sep = min(float(np.linalg.norm(pos[a] - pos[b], axis=1).min())
                  for a, b in itertools.combinations(range(len(pos)), 2))
    yc = chief_tr(tf + 1e-6)[0]
    pe = ve = 0.0
    for i in range(len(y)):
        e = rel_state(cfg, model, y[i], yc) - rel_state(cfg, model, slot_tr[assign[i]](tf + 1e-6)[0], yc)
        pe, ve = max(pe, np.linalg.norm(e[:3])), max(ve, np.linalg.norm(e[3:]))
    return dict(theta_deg=case.theta_deg, dv_mag=case.dv_mag, delay_orbits=case.delay_orbits,
                truth=truth, method=method, mode=mode, run=run, min_sep_m=min_sep,
                koz_viol=min_sep < cfg["planner"]["d_min"], term_pos_err_m=pe, term_vel_err_m_s=ve,
                executed_dv=executed_dv, nominal_dv=nominal_dv,
                dv_overhead_pct=100 * (executed_dv / nominal_dv - 1) if nominal_dv > 0 else np.nan,
                n_solves=n_solve, n_fail=n_fail, solve_t_total_s=float(sum(t_solve)),
                solve_t_max_s=float(max(t_solve)), assignment="-".join(map(str, assign)),
                fail_reasons=";".join(reasons))


def _job(a):
    try:
        return run_one(*a)
    except Exception as exc:
        cfg, case, method, mode, run, *_ = a
        return dict(theta_deg=case.theta_deg, dv_mag=case.dv_mag, delay_orbits=case.delay_orbits,
                    truth=cfg["step4"]["truth_model"], method=method, mode=mode, run=run,
                    error=f"{type(exc).__name__}: {exc}"[:200])


# ------------------------------ summary ------------------------------
def summarise(df: pd.DataFrame, d_min: float = 200.0, max_solves: int = 20) -> pd.DataFrame:
    rows = []
    for (tm, m, mode), g in df.groupby(["truth", "method", "mode"], sort=False):
        g = g[g["error"].isna()] if "error" in g else g
        rows.append(dict(truth=tm, method=m, mode=mode, label=f"{LABELS[m]} — {mode} loop", runs=len(g),
                         p_koz_viol=100 * g.koz_viol.mean(),
                         p_koz_viol_10pct=100 * (g.min_sep_m < 0.9 * d_min).mean(),
                         min_sep_p05=g.min_sep_m.quantile(.05),
                         pos_err_mean=g.term_pos_err_m.mean(), pos_err_p95=g.term_pos_err_m.quantile(.95),
                         vel_err_mean=1e3 * g.term_vel_err_m_s.mean(), vel_err_p95=1e3 * g.term_vel_err_m_s.quantile(.95),
                         dv_overhead_mean=g.dv_overhead_pct.mean(), dv_overhead_p95=g.dv_overhead_pct.quantile(.95),
                         solves_per_run=g.n_solves.mean(),
                         capped_pct=100 * (g.n_solves >= max_solves).mean() if mode == "closed" else 0.0,
                         pos_err_median_completed=g[g.n_solves < max_solves].term_pos_err_m.median()
                         if mode == "closed" else g.term_pos_err_m.median(),
                         resolve_fail_pct=100 * g.n_fail.sum() / max(g.n_solves.sum(), 1),
                         runs_with_fail_pct=100 * (g.n_fail > 0).mean()))
    return pd.DataFrame(rows)


SCOLS = {"truth": "Truth", "label": "Method — mode", "runs": "Runs", "p_koz_viol": "P(KOZ violation) [%]",
         "p_koz_viol_10pct": "P(sep < 180 m) [%]", "min_sep_p05": "Min sep. P5 [m]",
         "pos_err_mean": "Slot pos. err mean [m]", "pos_err_p95": "Slot pos. err P95 [m]",
         "vel_err_mean": "Slot vel. err mean [mm/s]", "vel_err_p95": "Slot vel. err P95 [mm/s]",
         "dv_overhead_mean": "ΔV overhead mean [%]", "dv_overhead_p95": "ΔV overhead P95 [%]",
         "solves_per_run": "Solves / run", "capped_pct": "Hit solve cap [%]",
         "pos_err_median_completed": "Slot pos. err median, uncapped runs [m]",
         "resolve_fail_pct": "Re-solve failures [%]"}
SFMT = {"runs": "d", "p_koz_viol": ".1f", "p_koz_viol_10pct": ".1f", "min_sep_p05": ".1f", "pos_err_mean": ".2f", "pos_err_p95": ".2f", "vel_err_mean": ".2f",
        "vel_err_p95": ".2f", "dv_overhead_mean": "+.1f", "dv_overhead_p95": "+.1f", "solves_per_run": ".1f", "capped_pct": ".1f", "pos_err_median_completed": ".2f",
        "resolve_fail_pct": ".2f"}


def fig_violation(t: pd.DataFrame, out, truth: str = "j2"):
    t = t[t.truth == truth]
    fig, ax = ps.new_fig("Keep-out violation probability under errors",
                         "Nonlinear J2 truth; navigation and burn-execution errors; open vs closed loop")
    methods = list(dict.fromkeys(t.method))
    x = np.arange(len(methods))
    for j, mode in enumerate(("open", "closed")):
        v = [t[(t.method == m) & (t["mode"] == mode)].p_koz_viol.iloc[0] for m in methods]
        bars = ax.bar(x + (j - 0.5) * 0.38, v, width=0.36,
                      color=[ps.METHOD_COLORS[m] for m in methods] if mode == "closed" else "none",
                      edgecolor=[ps.METHOD_COLORS[m] for m in methods], hatch=None if mode == "closed" else "////",
                      lw=1.2)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.6, f"{val:.1f}%", ha="center", fontsize=9, color=ps.INK_2)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="none", edgecolor=ps.INK_2, hatch="////", label="open loop"),
                       Patch(facecolor=ps.INK_2, label="closed loop (re-solve each burn)")], loc="upper right")
    ax.set_xticks(x, [LABELS[m] for m in methods])
    ax.set_ylabel("Runs violating the keep-out [%]")
    ax.grid(axis="x", visible=False)
    return ps.save(fig, out)


def fig_slot_err(df: pd.DataFrame, out, truth: str = "j2"):
    df = df[df.truth == truth]
    fig, axs = ps.new_fig("Terminal slot error under errors",
                          "Empirical CDF over all Monte Carlo runs; dashed = open loop, solid = closed loop",
                          figsize=(10, 4.2), ncols=2)
    for (m, mode), g in df.groupby(["method", "mode"], sort=False):
        for ax, col, sc in ((axs[0], "term_pos_err_m", 1), (axs[1], "term_vel_err_m_s", 1e3)):
            x = np.sort(g[col].dropna().to_numpy() * sc)
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=ps.METHOD_COLORS[m],
                    ls="-" if mode == "closed" else (0, (4, 2)), label=f"{LABELS[m]}, {mode}")
            ax.set_xscale("log")
    axs[0].set_xlabel("Terminal slot position error [m]")
    axs[1].set_xlabel("Terminal slot velocity error [mm/s]")
    axs[0].set_ylabel("Fraction of runs [–]")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    return ps.save(fig, out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--runs", type=int, help="override n_runs (debug)")
    ap.add_argument("--cases", type=int, help="use only the first N subset cases (debug)")
    args = ap.parse_args(argv)
    cfg = load(args.config)
    out = results_dir(cfg, "step4")
    s4 = cfg["step4"]
    from tqdm import tqdm

    sub = select_cases(cfg)
    if args.cases:
        sub = sub.iloc[:args.cases]
    sub.to_csv(out / "mc_cases.csv", index=False)
    nominal = {m: pd.read_csv(cfg["paths"]["results"] / "step1" / f"sweep_{m}.csv").set_index(KEYS).total_dv
               for m in s4["methods"]}
    n_runs = args.runs or s4["n_runs"]
    path = out / "mc_runs.csv"
    if args.reuse and path.exists():
        df = pd.read_csv(path)
    else:
        import copy
        jobs = []
        truths = [(s4["truth_model"], n_runs)] + [(tm, min(n_runs, s4["diagnostic_n_runs"]))
                                                   for tm in s4.get("diagnostic_truth_models", [])]
        for tm, nr in truths:
            cfg_t = copy.deepcopy(cfg)
            cfg_t["step4"]["truth_model"] = tm
            for ci, r in sub.iterrows():
                c = Case(r.theta_deg, r.dv_mag, r.delay_orbits)
                for m in s4["methods"]:
                    for mode in s4["modes"]:
                        for run in range(nr):
                            jobs.append((cfg_t, c, m, mode, run, ci, float(nominal[m].loc[c.key])))
        # Rows are appended as runs finish, so an interrupted run resumes where it stopped.
        import csv
        from concurrent.futures import as_completed
        fields = ["theta_deg", "dv_mag", "delay_orbits", "truth", "method", "mode", "run", "min_sep_m",
                  "koz_viol", "term_pos_err_m", "term_vel_err_m_s", "executed_dv", "nominal_dv",
                  "dv_overhead_pct", "n_solves", "n_fail", "solve_t_total_s", "solve_t_max_s",
                  "assignment", "fail_reasons", "error"]
        done = set()
        if path.exists():
            prev = pd.read_csv(path)
            done = {(r.truth, r.theta_deg, r.dv_mag, r.delay_orbits, r.method, r.mode, int(r.run))
                    for r in prev.itertuples()}
        todo = [j for j in jobs if (j[0]["step4"]["truth_model"], j[1].theta_deg, j[1].dv_mag,
                                    j[1].delay_orbits, j[2], j[3], j[4]) not in done]
        print(f"{len(jobs)} runs, {len(done)} already in {path.name}, {len(todo)} to go", flush=True)
        new_file = not path.exists()
        with path.open("a", newline="") as f, ProcessPoolExecutor(cfg["meta"]["workers"]) as pool:
            w = csv.DictWriter(f, fieldnames=fields, restval="", extrasaction="ignore")
            if new_file:
                w.writeheader()
            futs = [pool.submit(_job, j) for j in todo]
            for fu in tqdm(as_completed(futs), total=len(futs), desc="step4", mininterval=30):
                w.writerow(fu.result())
                f.flush()
        df = pd.read_csv(path)
    # keep exactly the configured runs per truth model (a resumed file may hold extra)
    limits = {s4["truth_model"]: n_runs, **{tm: min(n_runs, s4["diagnostic_n_runs"])
                                             for tm in s4.get("diagnostic_truth_models", [])}}
    df = df[df.apply(lambda r: r.run < limits.get(r.truth, 0), axis=1)].reset_index(drop=True)
    t = summarise(df, cfg["planner"]["d_min"], s4["max_resolves"])
    t.to_csv(out / "robustness_table.csv", index=False)
    md = to_markdown(t, SCOLS, SFMT)
    (out / "robustness_table.md").write_text(md + "\n")
    figs = [fig_violation(t, out / "fig_koz_violation_probability.png", s4["truth_model"]),
            fig_slot_err(df, out / "fig_slot_error_cdf.png", s4["truth_model"])]
    errs = int(df["error"].notna().sum()) if "error" in df else 0
    rep = ["# Step 4 — robustness Monte Carlo", "",
           f"{len(sub)} cases × {n_runs} runs × {len(s4['methods'])} methods × {len(s4['modes'])} modes "
           f"in the `{s4['truth_model']}` truth model. Errors: nav σ = {s4['nav_sigma_pos_m']} m / "
           f"{1e3 * s4['nav_sigma_vel_m_s']:g} mm/s per axis; execution σ = {100 * s4['exec_sigma_mag']:g}% magnitude, "
           f"{s4['exec_sigma_point_deg']}° pointing per axis. Planner target: `{s4['slot_target']}` slot. "
           f"Runs that raised: {errs}.", "", md, "", "## Case subset", "",
           to_markdown(sub, {c: c for c in sub.columns}, {}), "", "## Figures", "",
           *[f"- `{p.relative_to(cfg['paths']['root'])}`" for p in figs], ""]
    (out / "step4_report.md").write_text("\n".join(rep))
    print("\n".join(rep[:6]))
    return dict(table=t, cases=sub)


if __name__ == "__main__":
    main()
