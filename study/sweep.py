"""Run one method over a list of cases in parallel and write a CSV + plan file."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cwsim import propagate_cw_with_impulses

from . import methods
from .config import scp_config
from .scenario import Case, build_case, min_separation_at, node_times

warnings.filterwarnings("ignore", message="Solution may be inaccurate")


def summarise(cfg: dict, plan, chief, sats, td: float, tf: float) -> dict:
    """Flatten a RecoveryPlan into one CSV row (no trajectories)."""
    d_min = cfg["planner"]["d_min"]
    n = chief.mean_motion
    names = [s.name for s in sats]
    per_sat = np.array([plan.per_sat_dv[nm] for nm in names])
    norms = [float(np.linalg.norm(dv)) for b in plan.burns.values() for _, dv in b]

    sep_nodes = min_separation_at(chief, sats, node_times(cfg, td, tf), plan.burns)
    pos_err = vel_err = 0.0
    for i, sat in enumerate(sats):
        x_tf = propagate_cw_with_impulses(sat.x0, n, np.array([tf + 1e-6]),
                                          list(sat.impulses) + plan.burns[sat.name])[0]
        err = x_tf - sats[plan.assignment[i]].x0
        pos_err, vel_err = max(pos_err, np.linalg.norm(err[:3])), max(vel_err, np.linalg.norm(err[3:]))

    s = plan.search or {}
    it_t = np.array(s.get("scp_iter_times_s", []), dtype=float)
    row = {
        "total_dv": plan.total_dv,
        **{f"dv_{nm}": plan.per_sat_dv[nm] for nm in names},
        "max_sat_dv": per_sat.max(), "min_sat_dv": per_sat.min(),
        "sat_dv_spread": per_sat.max() - per_sat.min(),
        "n_burns": len(norms), "max_burn_dv": max(norms, default=0.0),
        "assignment": "-".join(map(str, plan.assignment)),
        "reslotted": tuple(plan.assignment) != tuple(range(len(sats))),
        "objective": plan.objective,
        "min_sep_fine": plan.min_sep_recovery, "min_sep_nodes": sep_nodes,
        "koz_viol_fine": plan.min_sep_recovery < d_min, "koz_viol_nodes": sep_nodes < d_min,
        "slack_max": plan.slack_max, "iterations": plan.iterations, "converged": plan.converged,
        "term_pos_err_m": pos_err, "term_vel_err_m_s": vel_err,
        # branch and bound / timing
        "bnb_assignments": s.get("n_assignments", np.nan),
        "bnb_bounded": s.get("n_bounded", np.nan),
        "bnb_explored": s.get("n_explored", np.nan),
        "bnb_scp_solves": s.get("n_scp_solves", np.nan),
        "bnb_koz_free_exact": s.get("n_koz_free_exact", np.nan),
        "bnb_pruned": s.get("n_pruned", np.nan),
        "bnb_failed": s.get("n_failed", np.nan),
        "t_bound_s": s.get("t_bound_s", np.nan),
        "t_plan_s": s.get("t_total_s", np.nan),
        "scp_total_iters": int(sum(s.get("scp_iters", []))) if s else 0,
        "scp_iter_t_median_s": float(np.median(it_t)) if it_t.size else np.nan,
        "scp_iter_t_max_s": float(it_t.max()) if it_t.size else np.nan,
        "scp_solve_t_s": float(it_t.sum()) if it_t.size else 0.0,
        "scp_failures": ";".join(s.get("failures", [])),
        "solver_retries": s.get("solver_retries", 0),
    }
    return row


def burns_to_json(plan) -> dict:
    return {nm: [[float(t), *map(float, dv)] for t, dv in b] for nm, b in plan.burns.items()}


def run_case(cfg: dict, method: str, case: Case, overrides: dict | None = None,
             prune: bool = True) -> tuple[dict, dict | None]:
    chief, sats, td, tf = build_case(cfg, case)
    perturbed = cfg["scenario"]["perturbed"]
    row = dict(method=method, theta_deg=case.theta_deg, dv_mag=case.dv_mag,
               delay_orbits=case.delay_orbits, t_delay=td, tf=tf,
               sep_at_delay=min_separation_at(chief, sats, np.array([td])),
               status="ok", error="")
    burns = None
    t0 = time.perf_counter()
    try:
        p = methods.plan(method, chief, sats, td, tf, scp_config(cfg, **(overrides or {})),
                         perturbed, prune=prune)
        row.update(summarise(cfg, p, chief, sats, td, tf))
        burns = burns_to_json(p)
    except Exception as exc:  # record and keep sweeping
        row.update(status="error", error=f"{type(exc).__name__}: {exc}"[:300])
    row["runtime_s"] = time.perf_counter() - t0
    return row, burns


def _run(args):
    return run_case(*args)


def run_sweep(cfg: dict, method: str, cases: list[Case], out_csv: Path,
              overrides: dict | None = None, prune: bool = True, tag: str | None = None,
              workers: int | None = None, progress: bool = True) -> pd.DataFrame:
    """Run `method` on `cases`; write out_csv and a sibling plans JSON."""
    from tqdm import tqdm

    workers = workers or cfg["meta"]["workers"]
    jobs = [(cfg, method, c, overrides, prune) for c in cases]
    rows, plans = [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        it = pool.map(_run, jobs, chunksize=1)
        for (row, burns), c in tqdm(zip(it, cases), total=len(cases), disable=not progress,
                                    desc=tag or method, unit="case"):
            if tag:
                row["variant"] = tag
            rows.append(row)
            if burns is not None:
                plans[c.label] = burns
    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    out_csv.with_name(out_csv.stem + "_plans.json").write_text(json.dumps(plans))
    return df
