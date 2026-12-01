"""Is the two-impulse baseline fair? Optimise its two burn times.

The standard two-impulse plan burns at t_d and t_f. Here we search every pair
of burn nodes t1 < t2 on the planner grid (90 s, same as the convex/SCP
plans): coast from t_d to t1, two-impulse transfer to the slot arriving at t2,
then hold the slot (an equilibrium, so holding is free). We record

    best      cheapest pair, ignoring the keep-out
    best_safe cheapest pair whose trajectory clears the 200 m keep-out
              (checked every 10 s over [t_d, t_f]; neighbors hold their slots)

and compare with the fixed-time two-impulse plan and the convex plan.

Run:  .venv/bin/python -m study.two_impulse_timing
Writes results/report/two_impulse_timing.csv and prints a summary.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cwsim.dynamics import cw_stm

from .config import load
from .scenario import Case, build_case, node_times

KEY = ["theta_deg", "dv_mag", "delay_orbits"]
IP = [0, 1]          # in-plane position indices (x, y)
IV = [3, 4]          # in-plane velocity indices


def _transfer_cost(n, x1, xs, tau):
    """In-plane two-impulse cost from state x1 to slot xs in time tau (vectorised over tau)."""
    out = np.full(tau.shape, np.inf)
    for k, t in enumerate(tau):
        P = cw_stm(n, t)
        rv = P[np.ix_(IP, IV)]
        if abs(np.linalg.det(rv)) < 1e-6 / n**2:      # near a full-orbit singularity
            continue
        v0p = np.linalg.solve(rv, xs[IP] - P[np.ix_(IP, IP)] @ x1[IP])
        dv1 = v0p - x1[IV]
        vf = P[np.ix_(IV, IP)] @ x1[IP] + P[np.ix_(IV, IV)] @ v0p
        dv2 = xs[IV] - vf
        out[k] = np.linalg.norm(dv1) + np.linalg.norm(dv2)
    return out


def _stm_batch(n, t):
    """Stack of CW STMs for an array of times, shape (K, 6, 6)."""
    return np.stack([cw_stm(n, float(tt)) for tt in np.atleast_1d(t)])


def _min_sep(n, x_d, td, t1, t2, xs, neighbors, tf, check_dt, cache):
    """Minimum distance to the (stationary) neighbor slots over [td, tf]."""
    times = cache["times"]
    x1 = cw_stm(n, t1 - td) @ x_d
    P = cw_stm(n, t2 - t1)
    rv = P[np.ix_(IP, IV)]
    v0p = np.linalg.solve(rv, xs[IP] - P[np.ix_(IP, IP)] @ x1[IP])
    x1p = x1.copy()
    x1p[IV] = v0p
    pos = np.repeat(xs[None, :3], times.size, axis=0)
    a = times <= t1
    pos[a] = cache["coast"][a]
    b = (times > t1) & (times <= t2)
    if b.any():
        pos[b] = _stm_batch(n, times[b] - t1)[:, :3, :] @ x1p
    return float(min(np.linalg.norm(pos - nb[:3], axis=1).min() for nb in neighbors))


def main():
    cfg = load()
    R = cfg["paths"]["results"]
    d_min = cfg["planner"]["d_min"]
    check_dt = cfg["planner"]["check_dt"]
    cw = pd.read_csv(R / "step1" / "sweep_cw.csv")[KEY + ["total_dv", "koz_viol_fine"]]
    cv = pd.read_csv(R / "step1" / "sweep_convex.csv")[KEY + ["total_dv", "koz_viol_fine"]]
    sc = pd.read_csv(R / "step1" / "sweep_scp_sat2.csv")[KEY + ["total_dv"]]
    rs = pd.read_csv(R / "step1" / "sweep_scp_reslot.csv")[KEY + ["total_dv"]]
    df = (cw.rename(columns={"total_dv": "cw_fixed", "koz_viol_fine": "cw_fixed_viol"})
          .merge(cv.rename(columns={"total_dv": "convex", "koz_viol_fine": "binding"}), on=KEY)
          .merge(sc.rename(columns={"total_dv": "scp_fixed"}), on=KEY)
          .merge(rs.rename(columns={"total_dv": "scp_reslot"}), on=KEY))

    rows = []
    for r in df.itertuples():
        case = Case(r.theta_deg, r.dv_mag, r.delay_orbits)
        chief, sats, td, tf = build_case(cfg, case)
        n = chief.mean_motion
        s2 = next(s for s in sats if s.name == cfg["scenario"]["perturbed"])
        # coast the hit satellite from t=0 (impulse at t=0) to t_d
        x0 = s2.x0.copy()
        x0[3:] += sum(dv for _, dv in s2.impulses)
        x_d = cw_stm(n, td) @ x0
        xs = s2.x0
        neighbors = [s.x0 for s in sats if s.name != s2.name]
        nodes = node_times(cfg, td, tf)
        times = np.arange(td, tf + check_dt / 2, check_dt)
        cache = dict(times=times, coast=_stm_batch(n, times - td)[:, :3, :] @ x_d)
        # cost of every (t1, t2) pair
        costs = []
        for i, t1 in enumerate(nodes[:-1]):
            x1 = cw_stm(n, t1 - td) @ x_d
            c = _transfer_cost(n, x1, xs, nodes[i + 1:] - t1)
            costs += [(c[j], t1, t2) for j, t2 in enumerate(nodes[i + 1:]) if np.isfinite(c[j])]
        costs.sort(key=lambda z: z[0])
        best = costs[0]
        sep_best = _min_sep(n, x_d, td, best[1], best[2], xs, neighbors, tf, check_dt, cache)
        safe = None
        for c, t1, t2 in costs[:3000]:
            if _min_sep(n, x_d, td, t1, t2, xs, neighbors, tf, check_dt, cache) >= d_min:
                safe = (c, t1, t2)
                break
        T = chief.period
        rows.append(dict(**dict(zip(KEY, case.key)), binding=bool(r.binding),
                         cw_fixed=r.cw_fixed, cw_fixed_viol=bool(r.cw_fixed_viol),
                         convex=r.convex, scp_fixed=r.scp_fixed, scp_reslot=r.scp_reslot,
                         ti_best=best[0], ti_best_t1=(best[1] - td) / T, ti_best_t2=(best[2] - td) / T,
                         ti_best_viol=sep_best < d_min,
                         ti_safe=safe[0] if safe else np.nan,
                         ti_safe_t1=(safe[1] - td) / T if safe else np.nan,
                         ti_safe_t2=(safe[2] - td) / T if safe else np.nan))
    out = pd.DataFrame(rows)
    out.to_csv(R / "report" / "two_impulse_timing.csv", index=False)

    def q(s):
        s = s.dropna()
        return dict(n=len(s), median=round(float(s.median()), 3), mean=round(float(s.mean()), 3),
                    p95=round(float(s.quantile(.95)), 3), max=round(float(s.max()), 3),
                    min=round(float(s.min()), 3))

    B = out[out.binding]
    summ = dict(
        all=dict(fixed_over_convex=q(out.cw_fixed / out.convex), best_over_convex=q(out.ti_best / out.convex),
                 fixed_viol_pct=100 * out.cw_fixed_viol.mean(), best_viol_pct=100 * out.ti_best_viol.mean(),
                 gap_closed_by_timing_pct=q(100 * (out.cw_fixed - out.ti_best) / (out.cw_fixed - out.convex)),
                 best_t1_orbits=q(out.ti_best_t1), best_t2_orbits=q(out.ti_best_t2)),
        binding=dict(n=len(B), best_over_convex=q(B.ti_best / B.convex), best_viol_pct=100 * B.ti_best_viol.mean(),
                     safe_found=int(B.ti_safe.notna().sum()),
                     safe_over_convex_pct=q(100 * (B.ti_safe / B.convex - 1)),
                     scp_fixed_over_convex_pct=q(100 * (B.scp_fixed / B.convex - 1)),
                     scp_reslot_over_convex_pct=q(100 * (B.scp_reslot / B.convex - 1)),
                     scp_fixed_vs_safe_ti_pct=q(100 * (B.scp_fixed / B.ti_safe - 1)),
                     scp_reslot_vs_safe_ti_pct=q(100 * (B.scp_reslot / B.ti_safe - 1))),
    )
    (R / "report" / "two_impulse_timing.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
