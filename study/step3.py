"""Step 3: validate every CW plan in a nonlinear model (two-body, + J2, + drag).

For each plan saved by Steps 1-2 (results/step*/sweep_*_plans.json):
  * initial ECI states: satellites phased along the chief's orbit
    (cwsim.nonlinear.phased_state), disturbance applied at t = 0;
  * planned burns (chief-LVLH axes) rotated to ECI with the nonlinear
    chief's LVLH frame at the burn time; DOP853 between burns;
  * slot reference = the unperturbed satellite propagated in the same model
    (where the slot physically is under J2/drag), so slot error measures the
    plan, not the natural evolution of the formation;
  * separation is checked densely (every dense_dt_s) and at the burn nodes.

Outputs in results/step3/: validation_<model>.csv per plan, sanity_*.csv,
validation_table.csv/.md, fig_*.png, step3_report.md.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import functools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from cwsim import cw_stm, propagate_cw_with_impulses
from cwsim.frames import (curvilinear_to_eci, eci_to_curvilinear, eci_to_relative_general,
                          relative_to_eci_general)
from cwsim.nonlinear import ForceModel, phased_state, propagate, propagate_lvlh_burns

from . import plotstyle as ps
from .config import load, results_dir
from .methods import LABELS
from .metrics import to_markdown
from .scenario import Case, build_case, disturbance, node_times, valid_cases

KEYS = ["theta_deg", "dv_mag", "delay_orbits"]


def models(cfg: dict) -> dict[str, ForceModel | None]:
    s = cfg["step3"]
    common = dict(rtol=s["rtol"], atol=s["atol"], rho0=s["rho0_kg_m3"], h0=cfg["scenario"]["altitude_m"],
                  scale_height=s["scale_height_m"], ballistic=s["ballistic_m2_kg"])
    out = {"cw": None, "two_body": ForceModel(j2=False, drag=False, **common)}
    if s["j2"]:
        out["j2"] = ForceModel(j2=True, drag=False, **common)
        if s["drag"]:
            out["j2_drag"] = ForceModel(j2=True, drag=True, **common)
    return out


# ------------------------------ one plan ------------------------------
@functools.lru_cache(maxsize=8)
def _reference(cfg_key: str, model_name: str, t_end: float):
    """Chief + unperturbed slot trajectories for one model (cached per process)."""
    cfg = json.loads(cfg_key)
    model = models(cfg)[model_name]
    chief, sats, _, _ = build_case(cfg, Case(0.0, 0.0, 1.0))
    r0, v0 = chief.state_eci(0.0)
    chief_tr = propagate(model, np.r_[r0, v0], 0.0, t_end)
    slots = [propagate(model, phased_state(r0, v0, s.x0[1]), 0.0, t_end) for s in sats]
    return chief_tr, slots


def _chief_accel(model, y):
    return model.accel(y[:3], y[3:])


def rel_state(cfg, model, y, yc) -> np.ndarray:
    """Deputy ECI state -> CW-frame relative state in the configured coordinates."""
    a = model.accel(yc[:3], yc[3:])
    if cfg["step3"]["relative_coords"] == "curvilinear":
        return eci_to_curvilinear(y[:3], y[3:], yc[:3], yc[3:], a)
    return eci_to_relative_general(y[:3], y[3:], yc[:3], yc[3:], a)


def dep_trajectory(cfg, model, chief_tr, y0, tf, burns_lvlh):
    return propagate_lvlh_burns(model, y0, 0.0, tf, burns_lvlh, chief_tr, cfg["step3"]["burn_frame"])


def simulate_nonlinear(cfg, model_name, case: Case, burns: dict, assignment: tuple[int, ...]) -> dict:
    model = models(cfg)[model_name]
    chief, sats, td, tf = build_case(cfg, case)
    t_end = (max(cfg["sweep"]["delay_orbits"]) + cfg["scenario"]["recovery_orbits"]) * chief.period + 10
    cfg_key = json.dumps({k: v for k, v in cfg.items() if k != "paths"}, sort_keys=True, default=str)
    chief_tr, slot_tr = _reference(cfg_key, model_name, t_end)
    y_c0 = chief_tr(0.0)[0]
    perturbed = cfg["scenario"]["perturbed"]

    trajs = []
    for s in sats:
        y0 = phased_state(y_c0[:3], y_c0[3:], s.x0[1])
        bl = [(0.0, disturbance(case))] if s.name == perturbed else []
        bl += [(t, np.array(dv)) for t, *dv in burns.get(s.name, [])]
        trajs.append(dep_trajectory(cfg, model, chief_tr, y0, tf + 1e-6, bl))

    # terminal slot error vs the unperturbed slot, in CW-frame coordinates (post final burn)
    yc = chief_tr(tf + 1e-6)[0]
    pos_err = vel_err = 0.0
    for i, tr in enumerate(trajs):
        e = (rel_state(cfg, model, tr(tf + 1e-6)[0], yc)
             - rel_state(cfg, model, slot_tr[assignment[i]](tf + 1e-6)[0], yc))
        pos_err, vel_err = max(pos_err, np.linalg.norm(e[:3])), max(vel_err, np.linalg.norm(e[3:]))

    dt = cfg["step3"]["dense_dt_s"]
    t_dense = np.arange(td, tf + dt / 2, dt)
    t_nodes = node_times(cfg, td, tf)
    pos_d = [tr(t_dense)[:, :3] for tr in trajs]
    pos_n = [tr(t_nodes)[:, :3] for tr in trajs]
    return dict(term_pos_err_m=pos_err, term_vel_err_m_s=vel_err, **_seps(pos_d, pos_n, t_dense))


def simulate_cw(cfg, case: Case, burns: dict, assignment) -> dict:
    chief, sats, td, tf = build_case(cfg, case)
    n = chief.mean_motion
    bl = {nm: [(t, np.array(dv)) for t, *dv in b] for nm, b in burns.items()}
    dt = cfg["step3"]["dense_dt_s"]
    t_dense = np.arange(td, tf + dt / 2, dt)
    t_nodes = node_times(cfg, td, tf)
    pos_d, pos_n = [], []
    pos_err = vel_err = 0.0
    for i, s in enumerate(sats):
        imps = list(s.impulses) + bl.get(s.name, [])
        pos_d.append(propagate_cw_with_impulses(s.x0, n, t_dense, imps)[:, :3])
        pos_n.append(propagate_cw_with_impulses(s.x0, n, t_nodes, imps)[:, :3])
        x = propagate_cw_with_impulses(s.x0, n, np.array([tf + 1e-6]), imps)[0]
        e = x - sats[assignment[i]].x0
        pos_err, vel_err = max(pos_err, np.linalg.norm(e[:3])), max(vel_err, np.linalg.norm(e[3:]))
    return dict(term_pos_err_m=pos_err, term_vel_err_m_s=vel_err, **_seps(pos_d, pos_n, t_dense))


def _seps(pos_d, pos_n, t_dense) -> dict:
    import itertools
    md, mn, tmin = np.inf, np.inf, np.nan
    for a, b in itertools.combinations(range(len(pos_d)), 2):
        d = np.linalg.norm(pos_d[a] - pos_d[b], axis=1)
        k = int(np.argmin(d))
        if d[k] < md:
            md, tmin = float(d[k]), float(t_dense[k])
        mn = min(mn, float(np.linalg.norm(pos_n[a] - pos_n[b], axis=1).min()))
    return dict(min_sep_dense_m=md, min_sep_nodes_m=mn, t_min_sep_s=tmin)


def _job(args):
    cfg, model_name, case, burns, assignment, meta = args
    try:
        r = (simulate_cw(cfg, case, burns, assignment) if model_name == "cw"
             else simulate_nonlinear(cfg, model_name, case, burns, assignment))
        r["status"] = "ok"
    except Exception as exc:
        r = dict(status=f"error: {type(exc).__name__}: {exc}"[:200])
    return {**meta, "model": model_name, **r}


# ------------------------------ plan sources ------------------------------
def plan_sources(cfg) -> list[tuple[str, str, Path]]:
    """(method, objective variant, sweep csv) for every Step 1 / Step 2 plan set."""
    root = cfg["paths"]["results"]
    out = [(m, "sum", root / "step1" / f"sweep_{m}.csv") for m in cfg["step1"]["methods"]]
    for m in cfg["step2"]["methods"]:
        for p in sorted((root / "step2").glob(f"sweep_{m}_*.csv")):
            v = p.stem.removeprefix(f"sweep_{m}_")
            if v != "sum" and not v.endswith("_plans"):
                out.append((m, v, p))
    return [s for s in out if s[2].exists()]


def build_jobs(cfg, model_names, sources):
    jobs = []
    for m, v, csv in sources:
        df = pd.read_csv(csv)
        plans = json.loads(csv.with_name(csv.stem + "_plans.json").read_text())
        for r in df[df.status.eq("ok")].itertuples():
            c = Case(r.theta_deg, r.dv_mag, r.delay_orbits)
            assignment = tuple(int(x) for x in str(r.assignment).split("-"))
            meta = dict(method=m, variant=v, theta_deg=c.theta_deg, dv_mag=c.dv_mag,
                        delay_orbits=c.delay_orbits, planned_total_dv=r.total_dv,
                        planned_min_sep_fine=r.min_sep_fine)
            for mn in model_names:
                jobs.append((cfg, mn, c, plans[c.label], assignment, meta))
    return jobs


# ------------------------------ sanity checks ------------------------------
def sanity_checks(cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(1) two-body nonlinear vs CW STM for free drift; (2) energy conservation."""
    m2 = models(cfg)["two_body"]
    rows = []
    for mag in cfg["sweep"]["dv_mag_m_s"]:
        for th in (0.0, 90.0):
            chief, sats, _, _ = build_case(cfg, Case(th, mag, 1.0))
            n, T = chief.mean_motion, chief.period
            r0, v0 = chief.state_eci(0.0)
            x0 = np.zeros(6)
            x0[3:] = disturbance(Case(th, mag, 1.0))
            tr_c = propagate(m2, np.r_[r0, v0], 0.0, 3.2 * T)
            for coords in ("rectilinear", "curvilinear"):
                to_eci = relative_to_eci_general if coords == "rectilinear" else curvilinear_to_eci
                to_rel = eci_to_relative_general if coords == "rectilinear" else eci_to_curvilinear
                tr_d = propagate(m2, np.concatenate(to_eci(x0, r0, v0)), 0.0, 3.2 * T)
                for k in (0.5, 1.0, 2.0, 3.15):
                    t = k * T
                    yd, yc = tr_d(t)[0], tr_c(t)[0]
                    x_nl = to_rel(yd[:3], yd[3:], yc[:3], yc[3:])
                    x_cw = cw_stm(n, t) @ x0
                    rows.append(dict(coords=coords, dv_mag=mag, theta_deg=th, orbits=k,
                                     sep_cw_m=np.linalg.norm(x_cw[:3]),
                                     pos_err_m=np.linalg.norm(x_nl[:3] - x_cw[:3]),
                                     vel_err_m_s=np.linalg.norm(x_nl[3:] - x_cw[3:]),
                                     rel_pos_err=np.linalg.norm(x_nl[:3] - x_cw[:3]) / max(np.linalg.norm(x_cw[:3]), 1e-9)))
    stm = pd.DataFrame(rows)
    erows = []
    chief, *_ = build_case(cfg, Case(0.0, 0.1, 1.0))
    r0, v0 = chief.state_eci(0.0)
    for name, mdl in models(cfg).items():
        if mdl is None:
            continue
        T = chief.period
        tr = propagate(mdl, np.r_[r0, v0], 0.0, 3.2 * T)
        Y = tr(np.linspace(0, 3.2 * T, 4000))
        E = mdl.energy(Y[:, :3], Y[:, 3:])
        erows.append(dict(model=name, rel_energy_drift=float((E.max() - E.min()) / abs(E[0])),
                          conserved_expected=not mdl.drag))
    return stm, pd.DataFrame(erows)


# ------------------------------ tables & plots ------------------------------
def summary_table(df: pd.DataFrame, cfg) -> pd.DataFrame:
    d_min = cfg["planner"]["d_min"]
    tp, tv = cfg["step3"]["slot_tol_pos_m"], cfg["step3"]["slot_tol_vel_m_s"]
    rows = []
    for (m, v, mod), g in df[df.status.eq("ok")].groupby(["method", "variant", "model"], sort=False):
        dense_v = g.min_sep_dense_m < d_min
        node_v = g.min_sep_nodes_m < d_min
        rows.append(dict(
            method=m, variant=v, model=mod, n=len(g),
            pos_err_mean=g.term_pos_err_m.mean(), pos_err_p95=g.term_pos_err_m.quantile(.95),
            pos_err_max=g.term_pos_err_m.max(),
            vel_err_mean=g.term_vel_err_m_s.mean(), vel_err_p95=g.term_vel_err_m_s.quantile(.95),
            slot_miss_pct=100 * ((g.term_pos_err_m > tp) | (g.term_vel_err_m_s > tv)).mean(),
            koz_dense_pct=100 * dense_v.mean(), koz_nodes_pct=100 * node_v.mean(),
            koz_deep_pct=100 * (g.min_sep_dense_m < d_min - 5.0).mean(),
            between_nodes=int((dense_v & ~node_v).sum()),
            new_viol_vs_plan=int((dense_v & (g.planned_min_sep_fine >= d_min)).sum()),
            min_sep_min=g.min_sep_dense_m.min(),
        ))
    return pd.DataFrame(rows)


TCOLS = {"label": "Plan", "model": "Model", "n": "N", "pos_err_mean": "Slot pos. err mean [m]",
         "pos_err_p95": "Slot pos. err P95 [m]", "vel_err_mean": "Slot vel. err mean [mm/s]",
         "vel_err_p95": "Slot vel. err P95 [mm/s]", "slot_miss_pct": "Miss slot tol. [%]",
         "koz_dense_pct": "KOZ violated (1 s) [%]", "koz_nodes_pct": "KOZ violated (nodes) [%]",
         "koz_deep_pct": "Sep. < 195 m [%]", "min_sep_min": "Min sep. [m]",
         "between_nodes": "Between-node only [count]", "new_viol_vs_plan": "New vs CW plan [count]"}
TFMT = {"n": "d", "pos_err_mean": ".3f", "pos_err_p95": ".3f", "vel_err_mean": ".3f", "vel_err_p95": ".3f",
        "slot_miss_pct": ".1f", "koz_dense_pct": ".1f", "koz_nodes_pct": ".1f", "koz_deep_pct": ".1f",
        "min_sep_min": ".1f",
        "between_nodes": "d", "new_viol_vs_plan": "d"}
MODEL_LABEL = {"cw": "CW", "two_body": "Two-body", "j2": "Two-body + J2", "j2_drag": "J2 + drag"}
MODEL_COLORS = {"cw": ps.MUTED, "two_body": ps.CAT[6], "j2": ps.CAT[0], "j2_drag": ps.CAT[1]}


def fig_slot_hist(df, method, out):
    g = df[(df.method == method) & (df.variant == "sum") & df.status.eq("ok")]
    fig, axs = ps.new_fig(f"Terminal slot error — {LABELS[method]}",
                          "Plans computed in CW, executed open loop in each dynamics model",
                          figsize=(10, 4.2), ncols=2)
    for mod, gg in g.groupby("model", sort=False):
        if mod == "cw":
            continue
        for ax, col, scale, unit in ((axs[0], "term_pos_err_m", 1, "m"), (axs[1], "term_vel_err_m_s", 1e3, "mm/s")):
            x = np.clip(gg[col].to_numpy() * scale, 1e-4, None)
            bins = np.logspace(-4, np.log10(max(x.max(), 1e-3)) + 0.1, 40)
            ax.hist(x, bins=bins, histtype="step", lw=2, color=MODEL_COLORS[mod], label=MODEL_LABEL[mod])
            ax.set_xscale("log")
            ax.set_xlabel(f"Terminal slot {'position' if scale == 1 else 'velocity'} error [{unit}]")
    axs[0].set_ylabel("Plans [count]")
    axs[1].legend(loc="upper left")
    return ps.save(fig, out)


def fig_breakdown(df, out):
    g = df[(df.method == "scp_reslot") & (df.variant == "sum") & df.status.eq("ok") & (df.model == "j2")]
    g2 = df[(df.method == "scp_reslot") & (df.variant == "sum") & df.status.eq("ok") & (df.model == "two_body")]
    fig, ax = ps.new_fig("Where CW breaks down",
                         "Terminal slot error vs disturbance size and reaction delay — SCP + re-slotting")
    for mod, gg, mk in (("two_body", g2, "o"), ("j2", g, "s")):
        x = gg.dv_mag * gg.delay_orbits  # drift grows ~ dv * time
        ax.scatter(x + (0.002 if mod == "j2" else 0), gg.term_pos_err_m, s=18, marker=mk,
                   color=MODEL_COLORS[mod], alpha=0.6, edgecolor="none", label=MODEL_LABEL[mod])
    ax.set_yscale("log")
    ax.set_xlabel("Disturbance × reaction delay [m/s · orbit]")
    ax.set_ylabel("Terminal slot position error [m]")
    ax.legend(loc="lower right")
    return ps.save(fig, out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N jobs only")
    args = ap.parse_args(argv)
    cfg = load(args.config)
    out = results_dir(cfg, "step3")
    from tqdm import tqdm

    stm, energy = sanity_checks(cfg)
    stm.to_csv(out / "sanity_cw_vs_two_body.csv", index=False)
    energy.to_csv(out / "sanity_energy.csv", index=False)

    path = out / "validation_all.csv"
    if args.reuse and path.exists():
        df = pd.read_csv(path)
    else:
        jobs = build_jobs(cfg, list(models(cfg)), plan_sources(cfg))
        if args.limit:
            jobs = jobs[:args.limit]
        with ProcessPoolExecutor(cfg["meta"]["workers"]) as pool:
            rows = list(tqdm(pool.map(_job, jobs, chunksize=4), total=len(jobs), desc="step3"))
        df = pd.DataFrame(rows)
        df.to_csv(path, index=False)

    t = summary_table(df, cfg)
    t["label"] = [f"{LABELS[m]} ({v})" for m, v in zip(t.method, t.variant)]
    t["model"] = t.model.map(MODEL_LABEL)
    tt = t.copy()
    tt["vel_err_mean"] *= 1e3
    tt["vel_err_p95"] *= 1e3
    t.to_csv(out / "validation_table.csv", index=False)
    md = to_markdown(tt, TCOLS, TFMT)
    (out / "validation_table.md").write_text(md + "\n")

    figs = [fig_slot_hist(df, m, out / f"fig_slot_error_{m}.png") for m in ("scp_reslot", "convex", "cw")
            if (df.method == m).any()]
    figs.append(fig_breakdown(df, out / "fig_cw_breakdown.png"))
    stm_max = stm.groupby(["coords", "orbits"])[["sep_cw_m", "pos_err_m", "vel_err_m_s"]].max()
    rep = ["# Step 3 — validation beyond CW", "",
           "## Sanity checks", "",
           "Free drift after the disturbance, nonlinear two-body vs CW STM (worst over θ ∈ {0°, 90°} and all magnitudes):", "",
           to_markdown(stm_max.reset_index(), {c: c for c in stm_max.reset_index().columns},
                       {"orbits": ".2f", "sep_cw_m": ".0f", "pos_err_m": ".3f", "vel_err_m_s": ".2e"}), "",
           "Energy drift over 3.2 orbits (incl. J2 potential):", "",
           to_markdown(energy, {c: c for c in energy.columns}, {"rel_energy_drift": ".2e"}), "",
           "## Validation table", "", md, "", "## Figures", "",
           *[f"- `{p.relative_to(cfg['paths']['root'])}`" for p in figs], ""]
    (out / "step3_report.md").write_text("\n".join(rep))
    print("\n".join(rep))
    return dict(table=t, stm=stm, energy=energy)


if __name__ == "__main__":
    main()
