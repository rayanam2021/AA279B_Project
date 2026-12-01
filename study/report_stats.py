"""Numbers and figures for the final report (report/final.tex).

Everything is read from the Step 1 / Step 2 sweep outputs in results/ and
re-propagated with the CW STM where needed; nothing is re-solved.

Run:  .venv/bin/python -m study.report_stats
Writes results/report/{report_numbers.json, binding_by_delay.csv,
endtime_check.csv, fig_*.png}.

"Binding" cases are the ones where the keep-out-free convex plan violates the
200 m keep-out (fine 10 s check). In every other case every SCP variant returns
the convex plan itself, so including them would dilute the cost of safety and
the value of re-slotting toward zero.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cwsim.dynamics import propagate_cw_with_impulses

from .config import load
import matplotlib.pyplot as plt

from .plotstyle import CAT, METHOD_COLORS, MUTED, STYLE
from .scenario import Case, build_case

KEY = ["theta_deg", "dv_mag", "delay_orbits"]


def _q(s: pd.Series) -> dict:
    s = s.dropna()
    return dict(n=int(len(s)), mean=float(s.mean()), median=float(s.median()),
                q25=float(s.quantile(.25)), q75=float(s.quantile(.75)),
                p95=float(s.quantile(.95)), max=float(s.max()), min=float(s.min()))


def _load(R, step, name):
    return pd.read_csv(R / step / f"sweep_{name}.csv")


def _label(r) -> str:
    return Case(r.theta_deg, r.dv_mag, r.delay_orbits).label


def main():
    cfg = load()
    R = cfg["paths"]["results"]
    out = R / "report"
    out.mkdir(parents=True, exist_ok=True)

    m = {k: _load(R, "step1", k) for k in ["cw", "convex", "scp_sat2", "scp_all", "scp_reslot"]}
    df = m["convex"][KEY + ["total_dv", "koz_viol_fine", "min_sep_fine", "t_delay", "tf"]].rename(
        columns={"total_dv": "lb", "koz_viol_fine": "lb_viol", "min_sep_fine": "lb_sep"})
    for k in ["cw", "scp_sat2", "scp_all", "scp_reslot"]:
        cols = ["total_dv", "koz_viol_fine", "min_sep_fine", "max_sat_dv", "dv_Sat-1", "dv_Sat-2",
                "dv_Sat-3", "reslotted", "term_pos_err_m", "term_vel_err_m_s", "bnb_explored",
                "bnb_scp_solves", "bnb_koz_free_exact", "t_plan_s", "runtime_s", "iterations"]
        sub = m[k][KEY + cols].rename(columns={c: f"{k}:{c}" for c in cols})
        df = df.merge(sub, on=KEY, how="left")
    bf = _load(R, "step1", "scp_reslot_bruteforce")[KEY + ["total_dv", "runtime_s"]].rename(
        columns={"total_dv": "brute_dv", "runtime_s": "brute_runtime_s"})
    df = df.merge(bf, on=KEY, how="left")

    N = len(df)
    B = df[df.lb_viol.astype(bool)].copy()
    NB = df[~df.lb_viol.astype(bool)].copy()
    for k in ["cw", "scp_sat2", "scp_all", "scp_reslot"]:
        for d in (B, NB, df):
            d[f"prem_{k}"] = 100 * (d[f"{k}:total_dv"] / d.lb - 1)
    B["saving_reslot_vs_fixed"] = 100 * (1 - B["scp_reslot:total_dv"] / B["scp_sat2:total_dv"])
    B["recovered"] = 100 * (B["scp_sat2:total_dv"] - B["scp_reslot:total_dv"]) / (
        B["scp_sat2:total_dv"] - B.lb)
    sw = B[B["scp_reslot:reslotted"].astype(bool)]

    # ---- drift of the hit satellite at the delay, in spacings (when to swap)
    spacing = cfg["scenario"]["spacing_m"]
    drift = []
    for r in df.itertuples():
        chief, sats, td, tf = build_case(cfg, Case(r.theta_deg, r.dv_mag, r.delay_orbits))
        s2 = next(s for s in sats if s.name == cfg["scenario"]["perturbed"])
        x = propagate_cw_with_impulses(s2.x0, chief.mean_motion, np.array([td]), list(s2.impulses))[0]
        drift.append(abs(x[1] - s2.x0[1]) / spacing)
    df["drift_spacings"] = drift
    B = B.merge(df[KEY + ["drift_spacings"]], on=KEY)
    sw = B[B["scp_reslot:reslotted"].astype(bool)]

    # ---- end-time check: when does each satellite actually reach its final slot?
    # A coasting CW trajectory that ends on an equilibrium (slot) at tf must have
    # been on it since its last burn, so the arrival time is the last burn time.
    # We confirm this numerically and also record when the along-track order
    # of Sat-1/Sat-2 flips in swap cases.
    plans = json.load(open(R / "step1" / "sweep_scp_reslot_plans.json"))
    plans_fixed = json.load(open(R / "step1" / "sweep_scp_sat2_plans.json"))
    rows = []
    for r in B.itertuples():
        case = Case(r.theta_deg, r.dv_mag, r.delay_orbits)
        for method, P in (("scp_reslot", plans), ("scp_sat2", plans_fixed)):
            burns = P[case.label]
            chief, sats, td, tf = build_case(cfg, case)
            n = chief.mean_motion
            T = chief.period
            times = np.arange(0.0, tf + T + 1.0, 5.0)
            tr = {}
            for s in sats:
                imp = list(s.impulses) + [(b[0], np.array(b[1:4])) for b in burns.get(s.name, [])]
                tr[s.name] = propagate_cw_with_impulses(s.x0, n, times, imp)
            slots = {s.name: s.x0 for s in sats}
            # final slot = nearest slot at tf
            i_tf = np.searchsorted(times, tf)
            for s in sats:
                xf = propagate_cw_with_impulses(
                    s.x0, n, np.array([tf]),
                    list(s.impulses) + [(b[0], np.array(b[1:4])) for b in burns.get(s.name, [])])[0]
                slot = min(slots.values(), key=lambda q: np.linalg.norm(q[:3] - xf[:3]))
                err = np.linalg.norm(tr[s.name][:, :3] - slot[:3], axis=1)
                last_burn = max([b[0] for b in burns.get(s.name, [])], default=np.nan)
                inside = err < 1.0
                # first time after which the satellite stays within 1 m of its slot until tf + 1 orbit
                outside_idx = np.flatnonzero(~inside[: len(times)])
                arrive = times[outside_idx[-1] + 1] if outside_idx.size and outside_idx[-1] + 1 < len(times) \
                    else (times[0] if not outside_idx.size else np.nan)
                post = err[times >= tf]
                rows.append(dict(method=method, **dict(zip(KEY, case.key)), sat=s.name,
                                 n_burns=len(burns.get(s.name, [])),
                                 last_burn_frac=(last_burn - td) / (tf - td) if burns.get(s.name) else np.nan,
                                 arrive_frac=(arrive - td) / (tf - td) if np.isfinite(arrive) else np.nan,
                                 err_at_tf_m=float(err[i_tf]) if i_tf < len(err) else np.nan,
                                 max_err_after_tf_m=float(post.max()),
                                 moved=s.name != cfg["scenario"]["perturbed"] and bool(burns.get(s.name))))
    et = pd.DataFrame(rows)
    et.to_csv(out / "endtime_check.csv", index=False)

    # order flip time for swap cases (Sat-2 passes Sat-1 along track)
    flips = []
    for r in sw.itertuples():
        case = Case(r.theta_deg, r.dv_mag, r.delay_orbits)
        burns = plans[case.label]
        chief, sats, td, tf = build_case(cfg, case)
        times = np.arange(0.0, tf + 1.0, 5.0)
        y = {}
        for s in sats:
            imp = list(s.impulses) + [(b[0], np.array(b[1:4])) for b in burns.get(s.name, [])]
            y[s.name] = propagate_cw_with_impulses(s.x0, chief.mean_motion, times, imp)[:, 1]
        d = y["Sat-2"] - y["Sat-1"]
        idx = np.flatnonzero(np.sign(d) != np.sign(d[0]))
        t_flip = times[idx[0]] if idx.size else np.nan
        flips.append(dict(**dict(zip(KEY, case.key)), flip_before_delay=bool(t_flip < td),
                          flip_frac=(t_flip - td) / (tf - td)))
    fl = pd.DataFrame(flips)

    # ---- branch and bound
    bnb = dict(
        all=dict(explored=_q(df["scp_reslot:bnb_explored"]), scp=_q(df["scp_reslot:bnb_scp_solves"])),
        binding=dict(explored=_q(B["scp_reslot:bnb_explored"]), scp=_q(B["scp_reslot:bnb_scp_solves"]),
                     explored_hist=B["scp_reslot:bnb_explored"].value_counts().sort_index().to_dict(),
                     scp_hist=B["scp_reslot:bnb_scp_solves"].value_counts().sort_index().to_dict(),
                     time_bnb_s=float(B["scp_reslot:runtime_s"].sum()),
                     time_brute_s=float(B.brute_runtime_s.sum()),
                     max_rel_diff_vs_brute=float((B["scp_reslot:total_dv"] / B.brute_dv - 1).abs().max()),
                     swaps_solved_by_one_scp=int((sw["scp_reslot:bnb_scp_solves"] <= 1).sum())),
        nonbinding=dict(explored=_q(NB["scp_reslot:bnb_explored"]), scp=_q(NB["scp_reslot:bnb_scp_solves"])),
    )

    # ---- Step 2 objectives on binding cases only
    obj = {}
    for meth in ["scp_all", "scp_reslot"]:
        for v in ["sum", "hybrid_0.5", "hybrid_1", "hybrid_2", "minmax"]:
            p = R / "step2" / f"sweep_{meth}_{v}.csv"
            if not p.exists():
                continue
            s = pd.read_csv(p).merge(B[KEY + ["lb"]], on=KEY)
            obj[f"{meth}:{v}"] = dict(n=len(s), total_mean=float(s.total_dv.mean()),
                                      maxsat_mean=float(s.max_sat_dv.mean()),
                                      maxsat_p95=float(s.max_sat_dv.quantile(.95)),
                                      maxsat_worst=float(s.max_sat_dv.max()),
                                      min_sep=float(s.min_sep_fine.min()),
                                      reslot_pct=float(100 * s.reslotted.mean()) if "reslotted" in s else 0.0,
                                      viol=int(s.koz_viol_fine.sum()))

    # ---- by delay table
    byd = []
    for d, g in B.groupby("delay_orbits"):
        s = sw[sw.delay_orbits == d]
        byd.append(dict(delay_orbits=d, n_binding=len(g), n_cases=int((df.delay_orbits == d).sum()),
                        swaps=len(s),
                        fixed_med=g.prem_scp_sat2.median(), fixed_mean=g.prem_scp_sat2.mean(),
                        reslot_med=g.prem_scp_reslot.median(), reslot_mean=g.prem_scp_reslot.mean(),
                        cw_viol_pct=100 * g["cw:koz_viol_fine"].mean()))
    byd = pd.DataFrame(byd)
    byd.to_csv(out / "binding_by_delay.csv", index=False)

    neigh = (sw["scp_reslot:dv_Sat-1"] + sw["scp_reslot:dv_Sat-3"]) / sw["scp_reslot:total_dv"]
    allburn_diff = (df["scp_all:total_dv"] - df["scp_sat2:total_dv"]).abs()
    numbers = dict(
        N=N, n_binding=len(B), n_nonbinding=len(NB),
        lb_viol_pct=100 * len(B) / N,
        cw=dict(viol_pct_all=float(100 * df["cw:koz_viol_fine"].mean()),
                viol_pct_binding=float(100 * B["cw:koz_viol_fine"].mean()),
                ratio_all=_q(df["cw:total_dv"] / df.lb), ratio_binding=_q(B["cw:total_dv"] / B.lb),
                min_sep=float(df["cw:min_sep_fine"].min())),
        lb_sep_binding=_q(B.lb_sep),
        nonbinding_scp_equals_lb=dict(
            max_abs_diff_sat2=float((NB["scp_sat2:total_dv"] - NB.lb).abs().max()),
            max_abs_diff_reslot=float((NB["scp_reslot:total_dv"] - NB.lb).abs().max()),
            swaps=int(NB["scp_reslot:reslotted"].astype(bool).sum())),
        binding=dict(
            prem_fixed=_q(B.prem_scp_sat2), prem_all=_q(B.prem_scp_all), prem_reslot=_q(B.prem_scp_reslot),
            prem_cw=_q(B.prem_cw),
            dv_lb=_q(B.lb), dv_fixed=_q(B["scp_sat2:total_dv"]), dv_reslot=_q(B["scp_reslot:total_dv"]),
            mean_dv_fixed_over_lb_pct=float(100 * (B["scp_sat2:total_dv"].mean() / B.lb.mean() - 1)),
            mean_dv_reslot_over_lb_pct=float(100 * (B["scp_reslot:total_dv"].mean() / B.lb.mean() - 1)),
            saving_reslot_vs_fixed_all_binding=_q(B.saving_reslot_vs_fixed),
            swaps=len(sw), swap_pct=100 * len(sw) / len(B),
            saving_in_swaps=_q(sw.saving_reslot_vs_fixed),
            recovered_in_swaps=_q(sw.recovered),
            recovered_all_binding_median=float(B.recovered.median()),
            swaps_below_lb=int((sw["scp_reslot:total_dv"] < sw.lb * (1 - 1e-6)).sum()),
            min_sep_fixed=float(B["scp_sat2:min_sep_fine"].min()),
            min_sep_reslot=float(B["scp_reslot:min_sep_fine"].min()),
            iters_fixed=_q(B["scp_sat2:iterations"]),
            runtime_fixed=_q(B["scp_sat2:runtime_s"]), runtime_reslot=_q(B["scp_reslot:runtime_s"]),
            best=B.sort_values("saving_reslot_vs_fixed").iloc[-1][KEY + ["lb", "scp_sat2:total_dv",
                                                                       "scp_reslot:total_dv"]].to_dict(),
            drift_swap=_q(sw.drift_spacings), drift_noswap=_q(B[~B["scp_reslot:reslotted"].astype(bool)].drift_spacings),
            swap_rate_by_drift={f"{a}-{b}": dict(
                n=int(((B.drift_spacings >= a) & (B.drift_spacings < b)).sum()),
                swap_pct=float(100 * B[(B.drift_spacings >= a) & (B.drift_spacings < b)]["scp_reslot:reslotted"].astype(bool).mean())
                if ((B.drift_spacings >= a) & (B.drift_spacings < b)).any() else float("nan"))
                for a, b in [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 9.0)]},
        ),
        all_burn=dict(max_abs_total_diff=float(allburn_diff.max()),
                      max_neighbour_dv_fixed=float(df[["scp_all:dv_Sat-1", "scp_all:dv_Sat-3"]].max().max()),
                      neighbour_share_in_swaps=_q(100 * neigh),
                      max_sat_dv_swap=_q(sw["scp_reslot:max_sat_dv"]),
                      max_sat_dv_fixed_same_cases=_q(sw["scp_sat2:max_sat_dv"]),
                      max_sat_reduction_in_swaps=_q(100 * (1 - sw["scp_reslot:max_sat_dv"] / sw["scp_sat2:max_sat_dv"]))),
        bnb=bnb,
        objectives_binding=obj,
        endtime=dict(
            term_pos_err_max_m={k: float(df[f"{k}:term_pos_err_m"].max()) for k in ["scp_sat2", "scp_reslot"]},
            term_vel_err_max_mm_s={k: float(1e3 * df[f"{k}:term_vel_err_m_s"].max()) for k in ["scp_sat2", "scp_reslot"]},
            arrive_frac_burning_sats=_q(et[et.n_burns > 0].arrive_frac),
            last_burn_frac=_q(et[et.n_burns > 0].last_burn_frac),
            pct_burning_sats_arrive_at_tf=float(100 * (et[et.n_burns > 0].arrive_frac > 0.99).mean()),
            pct_arrive_before_last_90pct=float(100 * (et[et.n_burns > 0].arrive_frac < 0.9).mean()),
            max_err_after_tf_m=float(et.max_err_after_tf_m.max()),
            flip_before_delay_pct=float(100 * fl.flip_before_delay.mean()) if len(fl) else float("nan"),
            flip_frac=_q(fl[~fl.flip_before_delay].flip_frac) if len(fl) else {},
        ),
        by_delay=byd.to_dict(orient="records"),
    )
    (out / "report_numbers.json").write_text(json.dumps(numbers, indent=2, default=float))

    # ---------------- figures (no in-image titles: the report captions carry them)
    figures(out, B, sw, obj)
    print(json.dumps({k: numbers[k] for k in ["N", "n_binding"]}))
    print(f"wrote {out}")



def _fig(w=6.5, h=3.4, ncols=1):
    plt.rcParams.update(STYLE)
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "legend.fontsize": 10,
                         "xtick.labelsize": 10, "ytick.labelsize": 10})
    return plt.subplots(1, ncols, figsize=(w, h))


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figures(out, B, sw, obj):
    lab = {"scp_sat2": "SCP, fixed slots", "scp_reslot": "SCP + re-slotting"}

    # 1. cost of safety on binding cases (ECDF of premium over the bound)
    fig, ax = _fig(4.2, 3.3)
    for k in ["scp_sat2", "scp_reslot"]:
        v = np.sort(B[f"prem_{k}"].clip(lower=0).values)
        ax.step(v, np.arange(1, len(v) + 1) / len(v) * 100, where="post", color=METHOD_COLORS[k],
                label=f"{lab[k].replace('SCP, ', '').replace('SCP + ', '').capitalize()} (median {np.median(v):.1f}%)")
        ax.axvline(np.median(v), color=METHOD_COLORS[k], lw=1, ls=":")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 300)
    ax.set_xticks([0, 1, 2, 5, 10, 20, 50, 100, 200], ["0", "1", "2", "5", "10", "20", "50", "100", "200"])
    ax.set_xlabel("ΔV premium over convex plan [%]")
    ax.set_ylabel("Binding cases at or below [%]")
    ax.legend(loc="upper left")
    _save(fig, out / "fig_cost_of_safety.png")

    # 2. premium by delay (binding), fixed vs re-slot medians with IQR
    fig, ax = _fig(4.2, 3.3)
    ds = sorted(B.delay_orbits.unique())
    for off, k in [(-0.12, "scp_sat2"), (0.12, "scp_reslot")]:
        for j, d in enumerate(ds):
            v = B[B.delay_orbits == d][f"prem_{k}"]
            ax.plot([j + off] * 2, [v.quantile(.25), v.quantile(.75)], color=METHOD_COLORS[k], lw=3, alpha=.5)
            ax.plot(j + off, v.median(), "o", color=METHOD_COLORS[k], ms=7,
                    label=lab[k].replace("SCP, ", "").replace("SCP + ", "").capitalize() if j == 0 else None)
    ax.set_xticks(range(len(ds)), [f"{d:g}\n(n={int((B.delay_orbits == d).sum())})" for d in ds])
    ax.set_xlabel("Reaction delay [orbits]")
    ax.set_ylabel("ΔV premium over convex [%]")
    ax.legend(loc="upper left")
    _save(fig, out / "fig_premium_by_delay.png")

    # 3. when to swap: saving vs drift at delay
    fig, ax = _fig(4.2, 3.3)
    nos = B[~B["scp_reslot:reslotted"].astype(bool)]
    ax.scatter(nos.drift_spacings, nos.saving_reslot_vs_fixed, s=18, color=MUTED, label="kept original slots")
    ax.scatter(sw.drift_spacings, sw.saving_reslot_vs_fixed, s=18, color=METHOD_COLORS["scp_reslot"],
               label="swapped Sat-1/Sat-2")
    ax.set_xlabel("Drift of Sat-2 at the delay [spacings]")
    ax.set_ylabel("ΔV saving vs fixed slots [%]")
    ax.legend(loc="upper right")
    _save(fig, out / "fig_when_to_swap.png")

    # 4. branch and bound on binding cases
    fig, axs = _fig(4.6, 2.7, ncols=2)
    for ax, col, xl in [(axs[0], "scp_reslot:bnb_explored", "Assignments evaluated"),
                        (axs[1], "scp_reslot:bnb_scp_solves", "SCP solves")]:
        vc = B[col].value_counts().sort_index()
        ax.bar(vc.index, vc.values, width=0.6, color=METHOD_COLORS["scp_reslot"])
        for x, y in vc.items():
            ax.text(x, y + 2, str(y), ha="center", fontsize=9)
        ax.axvline(6, color=MUTED, ls="--", lw=1)
        ax.text(5.85, ax.get_ylim()[1] * 0.9, "brute\nforce", ha="right", va="top", fontsize=9, color=MUTED)
        ax.set_xticks(range(0, 7))
        ax.set_xlabel(xl)
        ax.set_ylabel("Binding cases")
    _save(fig, out / "fig_bnb_binding.png")

    # 5. fuel-balancing trade-off on binding cases
    fig, ax = _fig()
    names = {"sum": "sum", "hybrid_0.5": "λ=0.5", "hybrid_1": "λ=1", "hybrid_2": "λ=2", "minmax": "min-max"}
    for meth, col, l in [("scp_all", METHOD_COLORS["scp_all"], "SCP, fixed slots, all may burn"),
                         ("scp_reslot", METHOD_COLORS["scp_reslot"], "SCP + re-slotting")]:
        pts = [(obj[f"{meth}:{v}"]["total_mean"], obj[f"{meth}:{v}"]["maxsat_p95"], n)
               for v, n in names.items() if f"{meth}:{v}" in obj]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=col, ms=5, label=l)
        for x, y, n in pts:
            ax.annotate(n, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=9)
    ax.set_xlabel("Mean total constellation ΔV [m/s]")
    ax.set_ylabel("P95 of largest single-satellite ΔV [m/s]")
    ax.legend(loc="upper right")
    _save(fig, out / "fig_balancing_tradeoff.png")


if __name__ == "__main__":
    main()
