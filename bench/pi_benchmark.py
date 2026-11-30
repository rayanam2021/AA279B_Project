#!/usr/bin/env python3
"""Processor-in-the-loop timing benchmark for the formation-recovery planners.

Self-contained apart from the repository's `cwsim/` package (pure numpy + cvxpy;
no pandas, matplotlib or pyvista). Runs a fixed set of representative cases
(bench/cases.json, exported by `python -m study.step5`) and reports timing
statistics for:
    convex       single minimum-dv SOCP (keep-out ignored)
    scp_sat2     SCP with keep-out, fixed slots, perturbed satellite only
    scp_reslot   SCP with keep-out + branch-and-bound slot reassignment

Usage (from the repository root):
    python3 bench/pi_benchmark.py                       # defaults from cases.json
    python3 bench/pi_benchmark.py --repeats 3 --methods convex scp_sat2
    python3 bench/pi_benchmark.py --solver ECOS         # if installed

Writes bench/results_<hostname>.json and .csv, and prints a summary table.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # single-threaded, like a flight processor core

import argparse
import csv
import json
import platform
import socket
import statistics
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from cwsim.orbits import CircularOrbit  # noqa: E402
from cwsim.satellites import along_track_formation  # noqa: E402
from cwsim.scp import (ScpConfig, convex_guess, plan_recovery)  # noqa: E402


def build_case(scn: dict, case: dict):
    chief = CircularOrbit(altitude=scn["altitude_m"], inclination=np.radians(scn["inclination_deg"]))
    sats = along_track_formation(spacing=scn["spacing_m"], count=scn["n_sats"])
    th = np.radians(case["theta_deg"])
    next(s for s in sats if s.name == scn["perturbed"]).add_impulse(
        0.0, case["dv_mag"] * np.array([np.cos(th), np.sin(th), 0.0]))
    td = case["delay_orbits"] * chief.period
    return chief, sats, td, td + scn["recovery_orbits"] * chief.period


def solve(method: str, scn: dict, cfg: ScpConfig, case: dict):
    chief, sats, td, tf = build_case(scn, case)
    p = scn["perturbed"]
    if method == "convex":
        return plan_recovery(chief, sats, td, tf, cfg, allow_reslot=False,
                             collision_avoidance=False, controlled=[p])
    if method == "scp_sat2":
        return plan_recovery(chief, sats, td, tf, cfg, allow_reslot=False, controlled=[p],
                             initial_guess=convex_guess)
    if method == "scp_reslot":
        return plan_recovery(chief, sats, td, tf, cfg, allow_reslot=True, initial_guess=convex_guess)
    raise ValueError(method)


def pct(x, q):
    x = sorted(x)
    if not x:
        return float("nan")
    k = (len(x) - 1) * q / 100
    lo, hi = int(np.floor(k)), int(np.ceil(k))
    return x[lo] + (x[hi] - x[lo]) * (k - lo)


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "hardware", "model")):
                return line.split(":", 1)[1].strip()
        return platform.processor()
    except OSError:
        return platform.processor() or platform.machine()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=str(HERE / "cases.json"))
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--methods", nargs="+")
    ap.add_argument("--solver", default=None, help="override the planner's solver (default from cases.json)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    spec = json.loads(Path(args.cases).read_text())
    scn, pl = spec["scenario"], dict(spec["planner"])
    if args.solver:
        pl["solver"] = args.solver
    fields = {f for f in ScpConfig.__dataclass_fields__}
    cfg = ScpConfig(**{k: v for k, v in pl.items() if k in fields})
    if args.solver:
        cfg.retry = ()
    methods = args.methods or spec["methods"]
    repeats = args.repeats or spec["repeats"]
    cases = spec["cases"]

    import cvxpy
    host = dict(hostname=socket.gethostname(), cpu=cpu_model(), machine=platform.machine(),
                system=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, cvxpy=cvxpy.__version__, solver=cfg.solver)
    print(json.dumps(host, indent=2))
    print(f"{len(cases)} cases x {repeats} repeats x {methods}")

    solve("scp_sat2", scn, cfg, cases[0])  # warm-up (imports, first compile)

    rows = []
    for m in methods:
        for ci, case in enumerate(cases):
            for r in range(repeats):
                t0 = time.perf_counter()
                plan = solve(m, scn, cfg, case)
                wall = time.perf_counter() - t0
                s = plan.search or {}
                it = s.get("scp_iter_times_s", [])
                rows.append(dict(method=m, case=ci, repeat=r, **case, wall_s=wall,
                                 scp_iters=len(it), scp_iter_mean_s=(sum(it) / len(it)) if it else 0.0,
                                 total_dv=plan.total_dv, converged=plan.converged,
                                 min_sep_m=plan.min_sep_recovery))
            print(f"  {m:10s} case {ci:2d}: median {statistics.median([x['wall_s'] for x in rows if x['method'] == m and x['case'] == ci]):.3f} s")

    summary = {}
    print(f"\n{'method':12s} {'median [s]':>11s} {'P95 [s]':>9s} {'max [s]':>9s} {'SCP iter mean [s]':>18s}")
    for m in methods:
        w = [x["wall_s"] for x in rows if x["method"] == m]
        its = [x["scp_iter_mean_s"] for x in rows if x["method"] == m and x["scp_iters"]]
        summary[m] = dict(n=len(w), median_s=statistics.median(w), p95_s=pct(w, 95), max_s=max(w),
                          scp_iter_mean_s=statistics.mean(its) if its else 0.0)
        print(f"{m:12s} {summary[m]['median_s']:11.3f} {summary[m]['p95_s']:9.3f} {summary[m]['max_s']:9.3f} "
              f"{summary[m]['scp_iter_mean_s']:18.4f}")

    out = Path(args.out) if args.out else HERE / f"results_{host['hostname']}"
    out.with_suffix(".json").write_text(json.dumps(dict(host=host, summary=summary, rows=rows), indent=2))
    with out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out.with_suffix('.json')} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
