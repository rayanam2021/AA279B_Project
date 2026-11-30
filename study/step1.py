"""Step 1: audit and reproduce the headline metrics with consistent definitions.

Outputs (results/step1/):
    cases.csv                       every grid case, flagged kept / excluded
    sweep_<method>.csv (+_plans)    fresh re-run of every method
    sweep_scp_reslot_bruteforce.csv SCP + re-slotting with pruning off (B&B check)
    metrics_table.csv / .md         the one consistent metrics table
    bnb_pruning.csv                 per-case nodes explored vs n!
    reconciliation.csv              slide numbers vs candidate denominators
    legacy_vs_fresh.csv             per-case agreement with the legacy CSVs
    step1_report.md                 everything above in prose + tables
    fig_*.png                       plots
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd

from . import plotstyle as ps
from .config import load, results_dir
from .legacy import legacy_vs_fresh, reconcile
from .methods import LABELS
from .metrics import METRIC_COLS, METRIC_FMT, method_table, to_markdown
from .scenario import all_cases, sep_at_delay, valid_cases
from .sweep import run_sweep

KEYS = ["theta_deg", "dv_mag", "delay_orbits"]


def get_sweep(cfg, method, cases, out, reuse, **kw) -> pd.DataFrame:
    if reuse and out.exists():
        return pd.read_csv(out)
    return run_sweep(cfg, method, cases, out, **kw)


def bnb_stats(df: pd.DataFrame, brute: pd.DataFrame | None, n_sats: int) -> tuple[pd.DataFrame, dict]:
    nfact = math.factorial(n_sats)
    d = df[df.status.eq("ok")][KEYS + ["bnb_assignments", "bnb_bounded", "bnb_explored",
                                       "bnb_scp_solves", "bnb_koz_free_exact", "bnb_pruned",
                                       "total_dv", "assignment", "t_plan_s"]].copy()
    d["n_factorial"] = nfact
    d["pruning_rate"] = 1 - d.bnb_explored / nfact
    d["scp_pruning_rate"] = 1 - d.bnb_scp_solves / nfact
    stats = {
        "n_factorial": nfact, "cases": len(d),
        "explored_mean": d.bnb_explored.mean(), "scp_solves_mean": d.bnb_scp_solves.mean(),
        "pruning_rate_mean_pct": 100 * d.pruning_rate.mean(),
        "scp_pruning_rate_mean_pct": 100 * d.scp_pruning_rate.mean(),
        "explored_total": int(d.bnb_explored.sum()), "brute_total": int(nfact * len(d)),
        "scp_solves_total": int(d.bnb_scp_solves.sum()),
        "explored_hist": d.bnb_explored.value_counts().sort_index().astype(int).to_dict(),
        "scp_solves_hist": d.bnb_scp_solves.value_counts().sort_index().astype(int).to_dict(),
    }
    if brute is not None:
        b = brute[brute.status.eq("ok")].set_index(KEYS)
        j = d.merge(b[["total_dv", "assignment", "t_plan_s"]].reset_index(), on=KEYS,
                    suffixes=("", "_brute"), how="inner")
        rel = (j.total_dv - j.total_dv_brute) / j.total_dv_brute
        stats.update(
            brute_cases=len(j),
            bnb_worse_than_brute=int((rel > 1e-4).sum()),
            bnb_better_than_brute=int((rel < -1e-4).sum()),
            max_rel_diff=float(rel.abs().max()),
            same_assignment=int((j.assignment.astype(str) == j.assignment_brute.astype(str)).sum()),
            time_bnb_total_s=float(j.t_plan_s.sum()), time_brute_total_s=float(j.t_plan_s_brute.sum()),
        )
        d = d.merge(brute[KEYS + ["total_dv", "t_plan_s"]].rename(
            columns={"total_dv": "total_dv_brute", "t_plan_s": "t_plan_s_brute"}), on=KEYS, how="left")
    return d, stats


# --------------------------------- plots ---------------------------------
def fig_dv_ecdf(dfs, out):
    fig, ax = ps.new_fig("Recovery ΔV across the sweep",
                         "Empirical CDF of total constellation ΔV; the two fixed-slot SCP curves coincide")
    for m, df in dfs.items():
        x = np.sort(df.loc[df.status.eq("ok"), "total_dv"].to_numpy())
        y = np.arange(1, len(x) + 1) / len(x)
        ls = (0, (5, 3)) if m == "convex" else "-"
        ax.step(x, y, where="post", color=ps.METHOD_COLORS[m], ls=ls, label=LABELS[m])
    ax.set_xscale("log")
    ax.set_xlabel("Total ΔV [m/s]")
    ax.set_ylabel("Fraction of cases [–]")
    ax.legend(loc="upper left", fontsize=10)
    return ps.save(fig, out)


def fig_koz(table, out):
    fig, ax = ps.new_fig("Keep-out violations by method",
                         "Share of cases with min. separation < 200 m during recovery")
    t = table.iloc[::-1]
    y = np.arange(len(t))
    ax.barh(y + 0.18, t.koz_viol_fine_pct, height=0.34,
            color=[ps.METHOD_COLORS[m] for m in t.method], label="10 s check grid")
    ax.barh(y - 0.18, t.koz_viol_nodes_pct, height=0.34, color="none",
            edgecolor=[ps.METHOD_COLORS[m] for m in t.method], hatch="////", lw=1.2,
            label="burn nodes only (90 s)")
    for yi, v in zip(y, t.koz_viol_fine_pct):
        ax.text(v + 0.8, yi + 0.18, f"{v:.1f}%", va="center", fontsize=10, color=ps.INK_2)
    ax.set_yticks(y, t.label)
    ax.set_xlabel("Cases violating the keep-out [%]")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=ps.INK_2, label="10 s check grid"),
                       Patch(facecolor="none", edgecolor=ps.INK_2, hatch="////", label="burn nodes only (90 s)")],
              loc="lower right")
    return ps.save(fig, out)


def fig_bnb(stats, out):
    fig, ax = ps.new_fig("Branch and bound vs brute force",
                         f"Slot assignments per case, out of n! = {stats['n_factorial']} "
                         f"({stats['cases']} cases)")
    nf = stats["n_factorial"]
    ks = np.arange(0, nf + 1)
    e = np.array([stats["explored_hist"].get(k, 0) for k in ks])
    s = np.array([stats["scp_solves_hist"].get(k, 0) for k in ks])
    ax.bar(ks - 0.2, e, width=0.38, color=ps.CAT[0], label="assignments evaluated")
    ax.bar(ks + 0.2, s, width=0.38, color=ps.CAT[1], label="assignments needing full SCP")
    ax.axvline(nf, color=ps.INK, ls=(0, (5, 3)), lw=1.5)
    ax.text(nf - 0.1, ax.get_ylim()[1] * 0.92, "brute force", ha="right", fontsize=10, color=ps.INK_2)
    ax.set_xticks(ks)
    ax.set_xlabel("Assignments per case [count]")
    ax.set_ylabel("Cases [count]")
    ax.legend(loc="upper center")
    return ps.save(fig, out)


# --------------------------------- main ----------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--reuse", action="store_true", help="reuse sweep CSVs already in results/step1")
    args = ap.parse_args(argv)
    cfg = load(args.config)
    out = results_dir(cfg, "step1")

    grid = all_cases(cfg)
    kept, dropped = valid_cases(cfg, grid)
    pd.DataFrame([dict(theta_deg=c.theta_deg, dv_mag=c.dv_mag, delay_orbits=c.delay_orbits,
                       sep_at_delay_m=sep_at_delay(cfg, c), kept=c in kept) for c in grid]
                 ).to_csv(out / "cases.csv", index=False)
    print(f"grid {len(grid)} cases, kept {len(kept)}, excluded {len(dropped)} (start in KOZ)")

    dfs = {m: get_sweep(cfg, m, kept, out / f"sweep_{m}.csv", args.reuse)
           for m in cfg["step1"]["methods"]}
    brute = None
    if cfg["step1"]["verify_bnb_exhaustive"]:
        brute = get_sweep(cfg, "scp_reslot", kept, out / "sweep_scp_reslot_bruteforce.csv",
                          args.reuse, prune=False, tag="bruteforce")

    table = method_table(dfs)
    table.to_csv(out / "metrics_table.csv", index=False)
    md_table = to_markdown(table, METRIC_COLS, METRIC_FMT)

    bnb, bstats = bnb_stats(dfs["scp_reslot"], brute, cfg["scenario"]["n_sats"])
    bnb.to_csv(out / "bnb_pruning.csv", index=False)
    (out / "bnb_stats.json").write_text(json.dumps(bstats, indent=2, default=float))

    rec, facts = reconcile()
    rec.to_csv(out / "reconciliation.csv", index=False)
    lvf = legacy_vs_fresh(dfs, cfg["paths"]["root"] / cfg["step1"]["legacy_dir"], cfg["step1"]["legacy_files"])
    lvf.to_csv(out / "legacy_vs_fresh.csv", index=False)

    figs = [fig_dv_ecdf(dfs, out / "fig_dv_ecdf.png"), fig_koz(table, out / "fig_koz_violations.png"),
            fig_bnb(bstats, out / "fig_bnb_pruning.png")]

    report = [
        "# Step 1 — audit and consistent metrics", "",
        f"Grid: {len(grid)} cases (θ {cfg['sweep']['theta_deg'][0]}–{cfg['sweep']['theta_deg'][-1]}°, "
        f"{len(cfg['sweep']['dv_mag_m_s'])} magnitudes, {len(cfg['sweep']['delay_orbits'])} delays). "
        f"Excluded {len(dropped)} cases that start inside a keep-out at t_delay → **N = {len(kept)}** "
        "is the denominator for every number below (failed solves stay in the denominator).", "",
        "## Metrics table", "", md_table, "",
        "## Branch and bound", "", "```json", json.dumps(bstats, indent=2, default=float), "```", "",
        "## Reconciliation with the slide numbers (legacy CSVs)", "",
        to_markdown(rec, {c: c for c in rec.columns}, {}), "",
        "```json", json.dumps(facts, indent=2, default=str), "```", "",
        "## Fresh re-run vs legacy CSVs", "", to_markdown(lvf, {c: c for c in lvf.columns}, {}), "",
        "## Figures", "", *[f"- `{p.relative_to(cfg['paths']['root'])}`" for p in figs], "",
    ]
    (out / "step1_report.md").write_text("\n".join(report))
    (out / "metrics_table.md").write_text(md_table + "\n")
    print(md_table)
    print(json.dumps(bstats, indent=2, default=float))
    print(lvf.to_string())
    return dict(table=table, bnb=bstats, rec=rec, facts=facts, lvf=lvf)


if __name__ == "__main__":
    main()
