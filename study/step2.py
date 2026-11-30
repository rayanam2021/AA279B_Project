"""Step 2: fuel-balancing objectives (sum vs min-max vs hybrid).

Variants (cwsim.scp.ScpConfig weights, all SOCPs via the epigraph variable t
with fuel_i <= t):
    sum         w_sum = 1,   w_balance = 0          min sum_i fuel_i
    minmax      w_sum = eps, w_balance = 1          min t (+ eps * sum tie-break)
    hybrid_<l>  w_sum = 1,   w_balance = l          min sum_i fuel_i + l * t

Outputs in results/step2/: sweep_<method>_<variant>.csv, objective_table.csv/.md,
fig_tradeoff.png, fig_max_sat_dv_ecdf.png, step2_report.md.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import plotstyle as ps
from .config import load, results_dir
from .methods import LABELS
from .metrics import to_markdown
from .scenario import valid_cases
from .sweep import run_sweep

KEYS = ["theta_deg", "dv_mag", "delay_orbits"]


def variants(cfg: dict) -> dict[str, dict]:
    s = cfg["step2"]
    v = {"sum": dict(w_sum=1.0, w_balance=0.0),
         "minmax": dict(w_sum=float(s["minmax_eps"]), w_balance=1.0)}
    for lam in s["hybrid_lambdas"]:
        v[f"hybrid_{lam:g}"] = dict(w_sum=1.0, w_balance=float(lam))
    return v


VARIANT_LABEL = {"sum": "Sum (min total ΔV)", "minmax": "Min-max"}


def vlabel(v: str) -> str:
    if v in VARIANT_LABEL:
        return VARIANT_LABEL[v]
    return f"Hybrid λ = {v.split('_', 1)[1]}"


def table(dfs: dict[tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for (m, v), df in dfs.items():
        ok = df.status.eq("ok")
        d = df[ok]
        conv = ok & df.converged.fillna(False).astype(bool)
        rows.append(dict(
            method=m, variant=v, label=f"{LABELS[m]} — {vlabel(v)}", n_cases=len(df),
            total_mean=d.total_dv.mean(), total_median=d.total_dv.median(), total_p95=d.total_dv.quantile(.95),
            maxsat_mean=d.max_sat_dv.mean(), maxsat_median=d.max_sat_dv.median(), maxsat_p95=d.max_sat_dv.quantile(.95),
            maxsat_worst=d.max_sat_dv.max(),
            spread_mean=d.sat_dv_spread.mean(),
            maxsat_share_mean=100 * (d.max_sat_dv / d.total_dv).mean(),
            koz_viol_pct=100 * df.koz_viol_fine.where(ok, True).astype(bool).mean(),
            converged_pct=100 * conv.mean(), reslotted_pct=100 * d.reslotted.astype(bool).mean(),
            neighbours_burn_pct=100 * ((d["dv_Sat-1"] > 1e-4) | (d["dv_Sat-3"] > 1e-4)).mean(),
        ))
    return pd.DataFrame(rows)


COLS = {"label": "Method — objective", "total_mean": "Total ΔV mean [m/s]", "total_p95": "Total ΔV P95 [m/s]",
        "maxsat_mean": "Max per-sat ΔV mean [m/s]", "maxsat_p95": "Max per-sat ΔV P95 [m/s]",
        "maxsat_worst": "Max per-sat ΔV worst [m/s]", "spread_mean": "Spread (max−min) mean [m/s]",
        "maxsat_share_mean": "Max sat share of total [%]", "koz_viol_pct": "KOZ violated [%]",
        "converged_pct": "Converged [%]", "reslotted_pct": "Re-slotted [%]",
        "neighbours_burn_pct": "Neighbours burn [%]"}
FMT = {k: ".4f" for k in COLS if k.startswith(("total", "maxsat_m", "maxsat_p", "maxsat_w", "spread"))}
FMT.update({"maxsat_share_mean": ".1f", "koz_viol_pct": ".1f", "converged_pct": ".1f",
            "reslotted_pct": ".1f", "neighbours_burn_pct": ".1f"})


def fig_tradeoff(t: pd.DataFrame, order: list[str], out):
    fig, ax = ps.new_fig("Fuel-balancing trade-off",
                         "Mean over the sweep; each point is one objective, sum → hybrid → min-max")
    markers = {"sum": "o", "minmax": "D"}
    for m, g in t.groupby("method", sort=False):
        g = g.set_index("variant").loc[order]
        c = ps.METHOD_COLORS[m]
        ax.plot(g.total_mean, g.maxsat_mean, color=c, lw=1.5, zorder=2, label=LABELS[m])
        for v, r in g.iterrows():
            ax.scatter(r.total_mean, r.maxsat_mean, s=60, marker=markers.get(v, "s"), color=c,
                       edgecolor=ps.SURFACE, linewidth=2, zorder=3)
            ax.annotate(vlabel(v).replace(" (min total ΔV)", ""), (r.total_mean, r.maxsat_mean),
                        xytext=(6, 4), textcoords="offset points", fontsize=9, color=ps.INK_2)
    ax.set_xlabel("Mean total constellation ΔV [m/s]")
    ax.set_ylabel("Mean max per-satellite ΔV [m/s]")
    ax.legend(loc="upper right")
    return ps.save(fig, out)


def fig_maxsat_ecdf(dfs, method: str, order: list[str], out):
    fig, ax = ps.new_fig(f"Worst-loaded satellite — {LABELS[method]}",
                         "Empirical CDF of the max per-satellite ΔV across the sweep")
    shades = ["#0d366b", "#256abf", "#6da7ec", "#9ec5f4", "#cde2fb"]  # one hue, light→dark by λ
    for i, v in enumerate(order):
        x = np.sort(dfs[(method, v)].max_sat_dv.dropna().to_numpy())
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post",
                color=shades[min(i, len(shades) - 1)], label=vlabel(v))
    ax.set_xscale("log")
    ax.set_xlabel("Max per-satellite ΔV [m/s]")
    ax.set_ylabel("Fraction of cases [–]")
    ax.legend(loc="lower right")
    return ps.save(fig, out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args(argv)
    cfg = load(args.config)
    out = results_dir(cfg, "step2")
    kept, _ = valid_cases(cfg)
    V = variants(cfg)
    order = ["sum"] + [v for v in V if v.startswith("hybrid")] + ["minmax"]

    dfs = {}
    for m in cfg["step2"]["methods"]:
        for v in order:
            path = out / f"sweep_{m}_{v}.csv"
            if args.reuse and path.exists():
                dfs[(m, v)] = pd.read_csv(path)
            else:
                dfs[(m, v)] = run_sweep(cfg, m, kept, path, overrides=V[v], tag=f"{m}:{v}")
    t = table(dfs)
    t.to_csv(out / "objective_table.csv", index=False)
    md = to_markdown(t, COLS, FMT)
    (out / "objective_table.md").write_text(md + "\n")

    # per-case effect of min-max vs sum
    effects = {}
    for m in cfg["step2"]["methods"]:
        j = dfs[(m, "sum")][KEYS + ["total_dv", "max_sat_dv"]].merge(
            dfs[(m, "minmax")][KEYS + ["total_dv", "max_sat_dv"]], on=KEYS, suffixes=("", "_mm"))
        changed = (j.max_sat_dv_mm < j.max_sat_dv * 0.99)
        effects[m] = dict(
            cases=len(j), cases_max_reduced_1pct=int(changed.sum()),
            median_max_reduction_pct_changed=float(100 * (1 - j.max_sat_dv_mm / j.max_sat_dv)[changed].median()) if changed.any() else 0.0,
            median_total_increase_pct_changed=float(100 * (j.total_dv_mm / j.total_dv - 1)[changed].median()) if changed.any() else 0.0,
            worst_max_sum=float(j.max_sat_dv.max()), worst_max_minmax=float(j.max_sat_dv_mm.max()),
        )
    (out / "minmax_effects.json").write_text(json.dumps(effects, indent=2))

    figs = [fig_tradeoff(t, order, out / "fig_tradeoff.png")]
    figs += [fig_maxsat_ecdf(dfs, m, order, out / f"fig_max_sat_dv_ecdf_{m}.png") for m in cfg["step2"]["methods"]]
    rep = ["# Step 2 — fuel-balancing objectives", "",
           f"N = {len(kept)} cases (start-in-KOZ excluded). Min-max uses ε = {cfg['step2']['minmax_eps']:g} "
           "on the total as a tie-break.", "", md, "", "## Min-max vs sum, per case", "",
           "```json", json.dumps(effects, indent=2), "```", "", "## Figures", "",
           *[f"- `{p.relative_to(cfg['paths']['root'])}`" for p in figs], ""]
    (out / "step2_report.md").write_text("\n".join(rep))
    print(md)
    print(json.dumps(effects, indent=2))
    return dict(table=t, effects=effects)


if __name__ == "__main__":
    main()
