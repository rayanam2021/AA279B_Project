"""Slide figures and headline numbers for the formation-recovery talk.

Reads the sweep CSVs written by configurable_scp_sweep.py (one row per
(theta_deg, dv_mag, delay_orbits) case), checks the headline numbers against an
earlier analysis, then writes 16:9 slide figures (PNG + SVG) and numbers.json
to results/slides/.

Run:
    .venv/bin/python my_trade_studies/make_slide_figures.py
    .venv/bin/python my_trade_studies/make_slide_figures.py --no-titles  # keep only the subtitle line
    .venv/bin/python my_trade_studies/make_slide_figures.py --force      # plot even if a check fails

Definitions (cases that start inside the keep-out are dropped first):
    safe            min_sep_recovery >= d_min
    keep-out binds  the keep-out-free lower-bound plan is unsafe
    premium         total_dv / lower_bound - 1
    swap saving     1 - swap_cost / fixed_cost
"""
import argparse
import csv
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from configurable_scp_sweep import (  # noqa: E402
    CONFIG, PERTURBED, RESULTS_DIR, SPACING_M, build_case)
from cwsim import propagate_cw_with_impulses  # noqa: E402
from cwsim.scp import convex_guess, plan_recovery  # noqa: E402

OUT_DIR = RESULTS_DIR / "slides"

# label -> sweep CSV in results/ (newest file with the same label if missing)
FILES = {
    "lb": "sweep_convex_20261118_174829.csv",            # keep-out-free optimum, own slot
    "cw": "sweep_cw_20261118_174740.csv",                # two-impulse baseline
    "fixed": "sweep_scp_convex_20261118_172439.csv",     # fixed slots, convex start
    "fixed_free": "sweep_scp_free_drift_20261118_170736.csv",       # fixed, free drift
    "swap": "sweep_scp_reslot_convex_20261118_160804.csv",          # swaps, convex start
    "swap_free": "sweep_scp_reslot_free_drift_20261118_173229.csv",  # swaps, free drift
}
EXAMPLE = (30.0, 0.10, 0.50)  # (theta_deg, dv_mag, delay_orbits) for figure D
SWAP_WINDOW = (0.75, 2.0)     # drift at delay [spacings] shaded in figure C

# Palette (matches plot_sweep_comparison.py). Grey is deliberate: the swap
# planner is the highlighted series, fixed slots the greyed reference.
INK, INK_2, MUTED, RULE, GRID = "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#e1e0d9"
SURFACE = "#fcfcfb"
BLUE, BLUE_LIGHT, BLUE_TINT = "#2a78d6", "#86b6ef", "#e3eefb"
GREY = MUTED                 # fixed slots
RED = "#c4314b"              # unsafe / two-impulse baseline
ORANGE = "#eb6834"           # free-drift initial guess (figure E only)
BLUE_RAMP = ["#eef4fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
             "#256abf", "#184f95", "#0d366b"]
LB_STYLE = dict(color=INK, lw=1.5, ls=(0, (5, 3)))

plt.rcParams.update({
    "font.family": "Arial", "font.size": 14,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": RULE, "axes.labelcolor": INK_2, "axes.labelsize": 15,
    "axes.titlesize": 15, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.fontsize": 14, "legend.frameon": False,
    "svg.fonttype": "none",
})
FIGSIZE = (10, 5.6)
TITLES = True


# ------------------------------- loading -------------------------------
def sweep_path(label_file: str) -> tuple[Path, str | None]:
    """Path of a sweep CSV, or the newest one with the same label if missing."""
    path = RESULTS_DIR / label_file
    if path.exists():
        return path, None
    label = Path(label_file).stem.removeprefix("sweep_").rsplit("_", 2)[0]
    pattern = re.compile(rf"sweep_{re.escape(label)}_\d{{8}}_\d{{6}}\.csv")
    found = sorted(p for p in RESULTS_DIR.iterdir() if pattern.fullmatch(p.name))
    if not found:
        raise SystemExit(f"no sweep CSV for label {label!r} in {RESULTS_DIR}")
    return found[-1], f"{label_file} missing, used {found[-1].name}"


def read_rows(path: Path) -> dict[tuple, dict]:
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if float(r["theta_deg"]) <= 170 + 1e-9]
    return {(float(r["theta_deg"]), float(r["dv_mag"]), float(r["delay_orbits"])): r
            for r in rows}


class Sweep:
    """One sweep's rows, aligned to a common list of case keys."""

    def __init__(self, path: Path, keys: list[tuple]):
        self.path, self.keys = path, keys
        self.rows = read_rows(path)
        missing = [k for k in keys if k not in self.rows]
        if missing:
            raise SystemExit(f"{path.name} lacks {len(missing)} cases, e.g. {missing[0]}")

    def num(self, col: str, ok_only: bool = True) -> np.ndarray:
        """Float column; NaN for blanks and (with ok_only) failed rows."""
        out = np.full(len(self.keys), np.nan)
        for i, k in enumerate(self.keys):
            r = self.rows[k]
            if (not ok_only or r["status"] == "ok") and r.get(col, "") != "":
                out[i] = float(r[col])
        return out

    def flag(self, col: str) -> np.ndarray:
        return np.array([self.rows[k].get(col) == "True" for k in self.keys])

    def text(self, col: str) -> np.ndarray:
        return np.array([self.rows[k].get(col, "") for k in self.keys])


def drift_at_delay(keys: list[tuple]) -> np.ndarray:
    """|along-track offset of the hit satellite from its slot| at t_delay [spacings]."""
    out = np.empty(len(keys))
    for i, case in enumerate(keys):
        chief, sats, td, _ = build_case(*case)
        sat = next(s for s in sats if s.name == PERTURBED)
        y = propagate_cw_with_impulses(sat.x0, chief.mean_motion, np.array([td]),
                                       sat.impulses)[0, 1]
        out[i] = abs(y - sat.x0[1]) / SPACING_M
    return out


def reach_next_orbit(keys: list[tuple], samples: int = 200) -> np.ndarray:
    """Farthest the hit satellite gets from its slot (along-track, in spacings)
    if left to coast for one more orbit after t_delay."""
    out = np.empty(len(keys))
    for i, case in enumerate(keys):
        chief, sats, td, _ = build_case(*case)
        sat = next(s for s in sats if s.name == PERTURBED)
        t = np.linspace(td, td + chief.period, samples)
        y = propagate_cw_with_impulses(sat.x0, chief.mean_motion, t, sat.impulses)[:, 1]
        out[i] = np.max(np.abs(y - sat.x0[1])) / SPACING_M
    return out


# ------------------------------- analysis -------------------------------
def analyse() -> tuple[dict, dict]:
    """Arrays for plotting (A) and the numbers for numbers.json (N)."""
    paths, notes = {}, []
    for label, name in FILES.items():
        paths[label], note = sweep_path(name)
        if note:
            notes.append(note)
    keys = sorted(read_rows(paths["swap"]))
    S = {label: Sweep(p, keys) for label, p in paths.items()}
    d_min = CONFIG.d_min

    theta = np.array([k[0] for k in keys])
    mag = np.array([k[1] for k in keys])
    delay = np.array([k[2] for k in keys])
    sep0 = S["swap"].num("sep_at_delay", ok_only=False)
    valid = sep0 >= d_min

    lb = S["lb"].num("total_dv")
    bind = valid & (S["lb"].num("min_sep_recovery") < d_min)
    fx, sw = S["fixed"].num("total_dv"), S["swap"].num("total_dv")
    swapped = valid & S["swap"].flag("reslotted")
    prem_fx, prem_sw = fx / lb - 1, sw / lb - 1
    saving = 1 - sw / fx
    with np.errstate(invalid="ignore", divide="ignore"):
        recovered = (fx - sw) / (fx - lb)
    rec_mask = bind & (fx - lb > 1e-3)

    best = int(np.nanargmax(np.where(bind, saving, -np.inf)))
    cw = S["cw"].num("total_dv")
    ff = S["fixed_free"].num("total_dv")
    sf = S["swap_free"].num("total_dv")
    ff_failed = valid & (S["fixed_free"].text("status") != "ok")
    sf_failed = valid & (S["swap_free"].text("status") != "ok")

    drift = drift_at_delay(keys)
    reach = reach_next_orbit(keys)
    A = dict(keys=keys, theta=theta, mag=mag, delay=delay, valid=valid, bind=bind,
             swapped=swapped, lb=lb, fx=fx, sw=sw, ff=ff, prem_fx=prem_fx,
             prem_sw=prem_sw, saving=saving, drift=drift, S=S, paths=paths)
    big = bind & (saving > 0.05)
    in_window = (drift >= SWAP_WINDOW[0]) & (drift < SWAP_WINDOW[1])
    short = valid & (reach < 1.0)

    def med(x, m):
        return float(np.nanmedian(x[m]))

    by_delay = {}
    for d in np.unique(delay):
        m = bind & (delay == d)
        by_delay[f"{d:g}"] = dict(
            n_binding=int(m.sum()),
            fixed_premium_pct=dict(zip(("q25", "median", "q75"),
                                       np.round(100 * np.nanpercentile(prem_fx[m], [25, 50, 75]), 2).tolist())),
            swap_premium_pct=dict(zip(("q25", "median", "q75"),
                                      np.round(100 * np.nanpercentile(prem_sw[m], [25, 50, 75]), 2).tolist())),
        )

    n1 = S["swap"].num("dv_Sat-1")
    per_sat_sw = np.stack([S["swap"].num(f"dv_Sat-{i}") for i in (1, 2, 3)])
    per_sat_fx = np.stack([S["fixed"].num(f"dv_Sat-{i}") for i in (1, 2, 3)])
    approach = S["swap"].num("min_separation", ok_only=False) < d_min

    def runtime(label):
        t = S[label].num("runtime_s")
        return dict(median_s=round(float(np.nanmedian(t)), 3),
                    p95_s=round(float(np.nanpercentile(t, 95)), 2))

    N = dict(
        n_cases=len(keys), n_valid=int(valid.sum()), n_start_in_keepout=int((~valid).sum()),
        n_binding=int(bind.sum()), n_swaps=int(swapped.sum()),
        swap_assignments=sorted(str(a) for a in set(S["swap"].text("assignment")[swapped])),
        swap_window=dict(
            drift_at_delay_spacings=list(SWAP_WINDOW),
            big_savers=int(big.sum()), big_savers_inside=int((big & in_window).sum()),
            binding_share_inside=round(float(np.mean(bind[valid & in_window])), 3),
            binding_share_outside=round(float(np.mean(bind[valid & ~in_window])), 3),
            median_saving_pct_binding_inside=round(100 * med(saving, bind & in_window), 1),
            median_saving_pct_binding_outside=round(100 * med(saving, bind & ~in_window), 1)),
        next_orbit_reach_below_one_spacing=dict(
            note="hit satellite left to coast for one more orbit after the delay never gets "
                 "one spacing from its slot",
            n_cases=int(short.sum()), n_binding=int((short & bind).sum()),
            n_swapped=int((short & swapped).sum())),
        n_swap_below_lower_bound=int(np.sum(valid & (sw < lb - 1e-4))),
        n_fixed_below_lower_bound=int(np.sum(valid & (fx < lb - 1e-4))),
        n_not_binding=int((valid & ~bind).sum()),
        n_not_binding_swapped=int((valid & ~bind & swapped).sum()),
        median_fixed_premium_pct_binding=round(100 * med(prem_fx, bind), 2),
        median_swap_premium_pct_binding=round(100 * med(prem_sw, bind), 2),
        median_premium_recovered_pct=round(100 * med(recovered, rec_mask), 1),
        n_swap_saves_over_half_pct=int(np.sum(bind & (saving > 0.005))),
        best_saving=dict(case=dict(zip(("theta_deg", "dv_mag", "delay_orbits"), keys[best])),
                         fixed_m_s=round(float(fx[best]), 4), swap_m_s=round(float(sw[best]), 4),
                         saving_pct=round(100 * float(saving[best]), 1)),
        n_swaps_single_convex_solve=int(np.sum(swapped & (S["swap"].num("iterations") == 1))),
        n_fixed_needing_scp_binding=int(np.sum(bind & (S["fixed"].num("iterations") > 1))),
        safe_fraction=dict(fixed=round(float(np.mean(S["fixed"].num("min_sep_recovery")[valid] >= d_min)), 3),
                           swap=round(float(np.mean(S["swap"].num("min_sep_recovery")[valid] >= d_min)), 3),
                           two_impulse=round(float(np.mean(S["cw"].num("min_sep_recovery")[valid] >= d_min)), 3),
                           lower_bound=round(float(np.mean(~bind[valid])), 3)),
        two_impulse_unsafe=int(np.sum(valid & (S["cw"].num("min_sep_recovery") < d_min))),
        two_impulse_cost_over_bound_median=round(med(cw / lb, valid), 2),
        free_drift_fixed=dict(
            n_worse_than_convex_start_1pct=int(np.sum(valid & (ff > 1.01 * fx))),
            n_better_than_convex_start_1pct=int(np.sum(valid & (ff < 0.99 * fx))),
            worst_m_s=round(float(np.nanmax(ff[valid])), 2),
            worst_over_bound=round(float(np.nanmax((ff / lb)[valid])), 1),
            n_failed=int(ff_failed.sum()),
            safe_fraction=round(float(np.nanmean(S["fixed_free"].num("min_sep_recovery")[valid & ~ff_failed] >= d_min)), 3)),
        free_drift_swap=dict(
            n_worse_than_convex_start_1pct=int(np.sum(valid & (sf > 1.01 * sw))),
            worst_over_convex_start=round(float(np.nanmax((sf / sw)[valid])), 2),
            n_failed=int(sf_failed.sum())),
        premium_by_delay=by_delay,
        neighbour_share_of_dv_in_swaps_median_pct=round(100 * med(n1 / sw, swapped), 1),
        largest_single_sat_fuel_in_swap_cases=dict(
            swap_median_m_s=round(float(np.nanmedian(np.nanmax(per_sat_sw[:, swapped], axis=0))), 4),
            fixed_median_m_s=round(float(np.nanmedian(np.nanmax(per_sat_fx[:, swapped], axis=0))), 4)),
        runtime={label: runtime(label) for label in ("fixed", "swap", "fixed_free", "swap_free", "lb", "cw")},
        close_approach_during_delay_fraction={f"{d:g}": round(float(np.mean(approach[delay == d])), 3)
                                              for d in np.unique(delay)},
        inputs={label: p.name for label, p in paths.items()},
        notes=notes,
    )
    lf = N["largest_single_sat_fuel_in_swap_cases"]
    lf["reduction_pct"] = round(100 * (1 - lf["swap_median_m_s"] / lf["fixed_median_m_s"]), 1)
    return A, N


def sanity_checks(N: dict) -> list[dict]:
    """Compare against the earlier analysis; tolerance covers rounding."""
    b, fd = N["best_saving"], N["free_drift_fixed"]
    expected = [
        ("valid cases", N["n_valid"], 340, 0),
        ("keep-out binds", N["n_binding"], 148, 0),
        ("swaps chosen", N["n_swaps"], 111, 0),
        ("swap assignments", N["swap_assignments"], ["1-0-2"], None),
        ("swap plans below lower bound", N["n_swap_below_lower_bound"], 0, 0),
        ("median fixed premium, binding [%]", N["median_fixed_premium_pct_binding"], 10.6, 0.06),
        ("median swap premium, binding [%]", N["median_swap_premium_pct_binding"], 2.5, 0.06),
        ("median premium recovered by swaps [%]", N["median_premium_recovered_pct"], 65, 0.6),
        ("best-saving case", tuple(b["case"].values()), EXAMPLE, None),
        ("best-saving fixed [m/s]", b["fixed_m_s"], 0.392, 0.0006),
        ("best-saving swap [m/s]", b["swap_m_s"], 0.235, 0.0006),
        ("swaps solved by one convex problem", N["n_swaps_single_convex_solve"], 99, 0),
        ("two-impulse unsafe", N["two_impulse_unsafe"], 124, 0),
        ("two-impulse cost / bound, median", N["two_impulse_cost_over_bound_median"], 2.76, 0.006),
        ("free-drift fixed: >1% worse than convex", fd["n_worse_than_convex_start_1pct"], 110, 0),
        ("free-drift fixed: worst [m/s]", fd["worst_m_s"], 161, 0.6),
        ("free-drift fixed: failures", fd["n_failed"], 1, 0),
    ]
    for d, (f_exp, s_exp) in zip(("0.1", "0.25", "0.5", "0.75", "1"),
                                 ((3.9, 3.9), (7.9, 5.4), (11.6, 1.9), (13.5, 0.3), (10.4, 0.4))):
        row = N["premium_by_delay"][d]
        expected.append((f"delay {d}: median fixed premium [%]", row["fixed_premium_pct"]["median"], f_exp, 0.06))
        expected.append((f"delay {d}: median swap premium [%]", row["swap_premium_pct"]["median"], s_exp, 0.06))
    out = []
    for name, actual, exp, tol in expected:
        ok = actual == exp if tol is None else abs(actual - exp) <= tol
        out.append(dict(check=name, expected=exp, actual=actual, ok=bool(ok)))
    return out


# ------------------------------- figure helpers -------------------------------
def new_fig(title: str, subtitle: str, figsize=FIGSIZE):
    """Figure with a left-aligned header (title + subtitle); returns (fig, body)."""
    fig = plt.figure(figsize=figsize, layout="constrained")
    lines = [(title, 18, INK, "bold")] if TITLES else []
    lines.append((subtitle, 14, INK_2, "normal"))
    head_h = 0.02 + 0.055 * len(lines)
    head, body = fig.subfigures(2, 1, height_ratios=[head_h, 1 - head_h])
    ys = [0.7, 0.2] if len(lines) > 1 else [0.5]
    for (text, size, color, weight), y in zip(lines, ys):
        head.text(0.012, y, text, fontsize=size, color=color, fontweight=weight,
                  ha="left", va="center")
    return fig, body


def pct_axis(axis, decimals=0):
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.{decimals}f}%"))


def save(fig, name: str) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [OUT_DIR / f"{name}.png", OUT_DIR / f"{name}.svg"]
    fig.savefig(paths[0], dpi=200)
    fig.savefig(paths[1])
    plt.close(fig)
    return paths


def nice_ceil(x: float, step: float) -> float:
    return step * np.ceil(x / step)


# ------------------------------- figures -------------------------------
def fig_a(A, N):
    m = A["bind"]
    x, y, s = 100 * A["prem_fx"][m], 100 * A["prem_sw"][m], A["swapped"][m]
    fig, body = new_fig(
        "Swapping cuts the keep-out's fuel premium but never beats the lower bound",
        f"Fuel premium over the keep-out-free optimum, {m.sum()} cases where the keep-out binds")
    ax = body.subplots()
    hi = nice_ceil(1.1 * np.nanpercentile(np.r_[x, y], 95), 10)
    lo = -0.1 * hi

    ax.plot([0, hi], [0, hi], color=RULE, lw=1.5, zorder=1)
    ax.text(0.47 * hi, 0.47 * hi + 0.08 * hi, "equal cost (no saving)", rotation=45,
            rotation_mode="anchor", transform_rotates_text=True, ha="center", va="bottom",
            color=INK_2, fontsize=14)
    ax.axhline(0, **LB_STYLE, zorder=1)
    ax.text(0.99 * hi, 0.5 * lo, "lower bound: no plan falls below it", ha="right",
            va="center", color=INK, fontsize=14)

    out_x, out_y = x > hi, y > hi
    inside = ~(out_x | out_y)
    for mask, color, label in ((s, BLUE, f"Swap chosen ({s.sum()})"),
                               (~s, GREY, f"Original order kept ({(~s).sum()})")):
        ax.scatter(x[mask & inside], y[mask & inside], s=60, color=color,
                   edgecolors=SURFACE, linewidths=1.2, zorder=3, label=label)
        for om, marker in ((mask & out_y, "^"), (mask & out_x & ~out_y, ">")):
            ax.scatter(np.minimum(x[om], hi), np.minimum(y[om], hi), s=110, marker=marker,
                       facecolors="none", edgecolors=color, linewidths=2, zorder=4)
    n_out = int((~inside).sum())
    ax.scatter([0], [0], s=110, facecolors="none", edgecolors=INK, linewidths=1.8, zorder=5,
               label=f"{N['n_not_binding']} cases at (0, 0): keep-out\nnever binds, planner never swaps")

    ax.set(xlim=(lo, hi * 1.03), ylim=(lo, hi * 1.03), aspect="equal",
           xlabel="Fixed slots: premium over the lower bound",
           ylabel="Swaps allowed: premium")
    pct_axis(ax.xaxis), pct_axis(ax.yaxis)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    if n_out:
        handles.append(Line2D([], [], marker="^", ls="none", markersize=10, markerfacecolor="none",
                              markeredgecolor=INK_2, markeredgewidth=2))
        mx = max(np.nanmax(x), np.nanmax(y))
        labels.append(f"{n_out} off-scale, pinned to edge\n(up to {mx:.0f}%)")
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    return save(fig, "fig_A_safety_premium_scatter")


def fig_b(A, N):
    fig, body = new_fig(
        "With swaps the keep-out costs under 1% once the delay reaches 0.75 orbit",
        "Median fuel premium over the keep-out-free optimum, cases where the keep-out binds "
        "(bars: middle 50%)")
    ax = body.subplots()
    delays = np.unique(A["delay"])
    xmax = 0
    for i, d in enumerate(delays):
        yrow = len(delays) - 1 - i
        m = A["bind"] & (A["delay"] == d)
        f, s = 100 * A["prem_fx"][m], 100 * A["prem_sw"][m]
        qf, qs = np.nanpercentile(f, [25, 50, 75]), np.nanpercentile(s, [25, 50, 75])
        xmax = max(xmax, qf[2], qs[2])
        ax.plot(qf[[0, 2]], [yrow + 0.17] * 2, color=GREY, lw=5, alpha=0.35,
                solid_capstyle="round", zorder=1)
        ax.plot(qs[[0, 2]], [yrow - 0.17] * 2, color=BLUE, lw=5, alpha=0.3,
                solid_capstyle="round", zorder=1)
        ax.plot([qs[1], qf[1]], [yrow, yrow], color=RULE, lw=3, zorder=2)
        ax.scatter(qf[1], yrow, s=170, color=GREY, edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.scatter(qs[1], yrow, s=170, color=BLUE, edgecolors=SURFACE, linewidths=2, zorder=3)
        if abs(qf[1] - qs[1]) < 0.6:
            ax.text(max(qf[1], qs[1]) + 0.5, yrow, f"{qf[1]:.1f}% both", va="center",
                    color=INK, fontsize=14)
        else:
            ax.text(qf[1] + 0.5, yrow, f"{qf[1]:.1f}%", va="center", color=INK, fontsize=14)
            ax.text(qs[1] - 0.5, yrow, f"{qs[1]:.1f}%", va="center", ha="right",
                    color=INK, fontsize=14)
        ax.text(1.01, yrow, f"n = {m.sum()}", transform=ax.get_yaxis_transform(),
                va="center", color=INK_2, fontsize=14)
        if np.isclose(d, 0.75):  # direct series labels on the widest row
            ax.text(qf[1], yrow + 0.38, "fixed slots", ha="center", color=INK_2, fontsize=14)
            ax.text(qs[1], yrow + 0.38, "swaps", ha="center", color=INK_2, fontsize=14)
    ax.set_yticks(range(len(delays)), [f"{d:g} orbit" for d in delays[::-1]])
    ax.set_ylim(-0.6, len(delays) - 0.4)
    right = nice_ceil(xmax * 1.05, 5)
    ax.set_xlim(-0.13 * right, right)  # room for value labels left of near-zero dots
    ax.set_xticks(np.arange(0, right + 1e-9, 5))
    ax.set_xlabel("Fuel premium over the lower bound")
    ax.set_ylabel("Reaction delay")
    pct_axis(ax.xaxis)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", markersize=11, color=GREY),
                       Line2D([], [], marker="o", ls="none", markersize=11, color=BLUE)],
              labels=["Fixed slots", "Slot swaps allowed"], loc="upper right", ncol=2)
    return save(fig, "fig_B_premium_by_delay")


def fig_c(A, N):
    v, b, s = A["valid"], A["bind"], A["swapped"]
    dr, sv = A["drift"], 100 * A["saving"]
    w = N["swap_window"]
    fig, body = new_fig(
        "Swaps pay off most often once the hit satellite has drifted about one spacing",
        f"Fuel saved by swapping vs. drift at the reaction delay; {w['big_savers_inside']} of the "
        f"{w['big_savers']} cases saving >5% fall in the shaded window")
    ax_top, ax = body.subplots(2, 1, sharex=True, height_ratios=[1, 2.8])
    width = 0.25
    edges = np.arange(0, nice_ceil(np.nanmax(dr[v]) + 1e-9, width) + width / 2, width)
    centers = 0.5 * (edges[:-1] + edges[1:])
    idx = np.digitize(dr, edges) - 1
    share, med = np.full(len(centers), np.nan), np.full(len(centers), np.nan)
    for j in range(len(centers)):
        inbin = v & (idx == j)
        if inbin.any():
            share[j] = 100 * np.mean(b[inbin])
        if np.sum(b & (idx == j)) >= 3:
            med[j] = np.nanmedian(sv[b & (idx == j)])
    for a in (ax_top, ax):
        a.axvspan(*SWAP_WINDOW, color=BLUE_TINT, zorder=0, lw=0)
    ax_top.bar(centers, share, width=width - 0.04, color=INK_2, zorder=2)
    ax_top.set_ylim(0, 105)
    ax_top.set_yticks([0, 50, 100])
    pct_axis(ax_top.yaxis)
    ax_top.set_ylabel("keep-out\nbinds", fontsize=14)
    ax_top.grid(axis="y", color=GRID, lw=0.8)
    ax_top.set_axisbelow(True)

    nb = v & ~b
    ax.scatter(dr[nb], np.zeros(nb.sum()), s=22, color=RULE, zorder=2,
               label=f"Keep-out doesn't bind ({nb.sum()})")
    ax.scatter(dr[b & ~s], sv[b & ~s], s=50, color=GREY, edgecolors=SURFACE, linewidths=1,
               zorder=3, label=f"Binds, order kept ({(b & ~s).sum()})")
    ax.scatter(dr[b & s], sv[b & s], s=50, color=BLUE, edgecolors=SURFACE, linewidths=1,
               zorder=3, label=f"Binds, swap chosen ({(b & s).sum()})")
    ok = np.isfinite(med)
    ax.plot(centers[ok], med[ok], color=INK, lw=2, marker="o", markersize=6, zorder=4,
            label="Median of binding cases")
    ymax = nice_ceil(np.nanmax(sv[b]) * 1.05, 10)
    ax.text(np.mean(SWAP_WINDOW), ymax * 0.97,
            f"swap window:\n{SWAP_WINDOW[0]:g}–{SWAP_WINDOW[1]:g} spacings", ha="center", va="top",
            color=INK, fontsize=14)
    ax.set_ylim(-2, ymax)
    ax.set_xlim(0, edges[-1])
    pct_axis(ax.yaxis)
    ax.set_ylabel("Fuel saved by swapping")
    ax.set_xlabel("Along-track drift of the hit satellite at the reaction delay "
                  f"[spacings of {SPACING_M / 1000:g} km]")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=14)
    return save(fig, "fig_C_when_to_swap")


def plan_example(A):
    """Re-plan the example case with both planners; check against the CSVs."""
    chief, sats, td, tf = build_case(*EXAMPLE)
    fixed = plan_recovery(chief, sats, td, tf, CONFIG, allow_reslot=False,
                          initial_guess=convex_guess, controlled=[PERTURBED])
    swap = plan_recovery(chief, sats, td, tf, CONFIG, allow_reslot=True,
                         initial_guess=convex_guess)
    i = A["keys"].index(EXAMPLE)
    match = dict(fixed=dict(replanned=round(fixed.total_dv, 4), csv=round(float(A["fx"][i]), 4)),
                 swap=dict(replanned=round(swap.total_dv, 4), csv=round(float(A["sw"][i]), 4)))
    for k in match.values():
        k["ok"] = abs(k["replanned"] - k["csv"]) < 1e-3
    return chief, sats, td, fixed, swap, match


def min_pair_sep(plan, names):
    pos = {n: plan.trajectories[n][:, :3] for n in names}
    return np.min([np.linalg.norm(pos[a] - pos[b], axis=1)
                   for a, b in itertools.combinations(names, 2)], axis=0)


def fig_d(A, N, example):
    chief, sats, td, fixed, swap, _ = example
    T = chief.period
    names = [s.name for s in sats]
    th, mag, dl = EXAMPLE
    saving = 100 * (1 - swap.total_dv / fixed.total_dv)
    fig, body = new_fig(
        f"In this case swapping saves {saving:.0f}% and still clears the keep-out",
        f"θ = {th:g}°, {mag:g} m/s kick, {dl:g}-orbit reaction delay; "
        "dotted: drift during the delay, dots: burns")
    gs = body.add_gridspec(2, 2, width_ratios=[1.25, 1])
    ax_f = body.add_subplot(gs[0, 0])
    ax_s = body.add_subplot(gs[1, 0], sharex=ax_f, sharey=ax_f)
    ax_r = body.add_subplot(gs[:, 1])

    slot_y = {s.name: s.x0[1] / 1000 for s in sats}
    for ax, plan, color, light, label in (
            (ax_f, fixed, GREY, RULE, f"Fixed slots: {fixed.total_dv:.3f} m/s"),
            (ax_s, swap, BLUE, BLUE_LIGHT, f"Swap Sat-1 / Sat-2: {swap.total_dv:.3f} m/s")):
        t = plan.times
        for name in names:
            traj = plan.trajectories[name]
            yk, xk = traj[:, 1] / 1000, traj[:, 0] / 1000
            burns = [b for b in plan.burns[name] if np.linalg.norm(b[1]) > 0]
            moved = np.ptp(yk) > 1e-3
            if not moved:
                ax.scatter(yk[0], xk[0], s=70, color=INK_2, zorder=4)
            else:
                c = color if name == PERTURBED else light
                pre = t <= td
                ax.plot(yk[pre], xk[pre], color=c, lw=1.6, ls=(0, (1, 2)), zorder=2)
                ax.plot(yk[~pre], xk[~pre], color=c, lw=2.2, zorder=3)
            for tb, _ in burns:
                k = int(np.argmin(np.abs(t - tb)))
                ax.scatter(yk[k], xk[k], s=26, color=INK, zorder=5)
        for ys in slot_y.values():
            ax.scatter(ys, 0, s=150, facecolors="none", edgecolors=MUTED, linewidths=1.2, zorder=1)
        ax.set_title(label, loc="left", fontsize=15)
        ax.set_ylabel("radial [km]")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    ax_s.set_xticks(list(slot_y.values()),
                    [f"{y:g}\nslot {i + 1}" for i, y in enumerate(slot_y.values())])
    ax_s.set_xlabel("along-track [km]")
    ax_s.invert_xaxis()  # along-track positive to the left (shared with ax_f)
    plt.setp(ax_f.get_xticklabels(), visible=False)

    # Which satellite is which (top panel only; the bottom one is too busy).
    for name, y in slot_y.items():
        tag = f"{name} (hit)" if name == PERTURBED else name
        ax_f.text(y - (0.04 if name == PERTURBED else 0), 0.07 if name != PERTURBED else 0.1,
                  tag, ha="left" if name == PERTURBED else "center", va="bottom",
                  color=INK, fontsize=14)

    for plan, color, label in ((fixed, GREY, "Fixed slots"), (swap, BLUE, "Swap")):
        sep = min_pair_sep(plan, names)
        ax_r.plot(plan.times / T, sep, color=color, lw=2.2, label=label, zorder=3)
    ax_r.axvspan(0, td / T, color=GRID, lw=0, zorder=0)
    ax_r.text(0.5 * td / T, 100, "delay:\nno burns", ha="center", va="center", color=INK_2,
              fontsize=14)
    ax_r.axhline(CONFIG.d_min, **LB_STYLE, zorder=2)
    ax_r.text(fixed.tf / T, CONFIG.d_min - 25, f"{CONFIG.d_min:g} m keep-out", ha="right",
              va="top", color=INK, fontsize=14)
    ax_r.set(ylim=(0, 1100), xlim=(0, fixed.tf / T), xlabel="time [orbits]",
             ylabel="closest pair separation [m]")
    ax_r.grid(color=GRID, lw=0.8)
    ax_r.set_axisbelow(True)
    # Empty corner: after the delay, before either curve climbs back up.
    ax_r.legend(loc="upper left", bbox_to_anchor=(0.22, 1.0))
    return save(fig, "fig_D_example_case")


def fig_e(A, N):
    v = A["valid"]
    rc = (A["fx"] / A["lb"])[v]
    rf = (A["ff"] / A["lb"])[v]
    n = v.sum()
    fd = N["free_drift_fixed"]
    fig, body = new_fig(
        "The convex warm start removes the SCP's bad local minima",
        f"Fixed-slot SCP, {n} cases: share of cases whose cost is within x times the lower bound")
    ax = body.subplots()
    for r, color, label in ((rc, GREY, "Convex warm start"),
                            (rf, ORANGE, "Free-drift (ballistic) start")):
        r = np.sort(r[np.isfinite(r)])
        y = 100 * np.arange(1, len(r) + 1) / n
        ax.step(np.r_[r[0], r], np.r_[0, y], where="post", color=color, lw=2.2,
                label=label, zorder=3)
        ax.text(r[-1], y[-1] + 1.5, f"worst {r[-1]:,.1f}×" if r[-1] < 100 else f"worst {r[-1]:,.0f}×",
                ha="right" if r[-1] > 100 else "left", va="bottom", color=INK, fontsize=14)
    ax.text(100, 90, f"worst free-drift case: {fd['worst_m_s']:.0f} m/s\n"
            f"{fd['n_failed']} case found no plan (curve ends at {n - fd['n_failed']}/{n})",
            ha="center", va="top", fontsize=14, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(0.9, nice_ceil(np.nanmax(rf) * 1.6, 1000))
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}×" if x in (1, 2, 5, 10, 100, 1000) else ""))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    pct_axis(ax.yaxis)
    ax.set_xlabel("Plan cost ÷ lower bound (log scale)")
    ax.set_ylabel("Share of cases")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    return save(fig, "fig_E_warm_start")


def fig_x(A, N):
    v = A["valid"]
    sv = np.where(v, 100 * A["saving"], np.nan)
    thetas, mags, delays = (np.unique(A[k]) for k in ("theta", "mag", "delay"))
    lookup = {k: (val, ok) for k, val, ok in zip(A["keys"], sv, v)}
    vmax = nice_ceil(np.nanmax(sv), 10)
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    koz_cmap = ListedColormap([INK])
    koz_cmap.set_bad((0, 0, 0, 0))
    fig, body = new_fig(
        "Swap savings cluster at 0.1 m/s kicks and delays of 0.25 orbit or more",
        "Fuel saved by swapping vs. fixed slots across the full sweep")
    axes = body.subplots(2, 2, sharex=True, sharey=True)
    for ax, mag in zip(axes.flat, mags):
        grid = np.array([[lookup[(t, mag, d)][0] for t in thetas] for d in delays])
        koz = np.array([[np.nan if lookup[(t, mag, d)][1] else 1.0 for t in thetas] for d in delays])
        im = ax.pcolormesh(thetas, np.arange(len(delays)), np.nan_to_num(grid, nan=0.0),
                           cmap=cmap, vmin=0, vmax=vmax, shading="nearest",
                           edgecolors=SURFACE, linewidth=1)
        ax.pcolormesh(thetas, np.arange(len(delays)), koz, cmap=koz_cmap, shading="nearest",
                      edgecolors=SURFACE, linewidth=1)
        ax.set_title(f"{mag:g} m/s kick", loc="left")
        ax.set_yticks(range(len(delays)), [f"{d:g}" for d in delays])
        ax.set_xticks([0, 30, 60, 90, 120, 150])
        for side in ax.spines.values():
            side.set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("kick angle θ [deg] (0 radial, 90 along-track)", fontsize=14)
    for ax in axes[:, 0]:
        ax.set_ylabel("delay [orbits]", fontsize=14)
    cb = body.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("fuel saved by swapping")
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
    cb.outline.set_visible(False)
    body.legend(handles=[Patch(color=INK, label="starts inside the keep-out (excluded)")],
                loc="outside lower right", fontsize=14)
    return save(fig, "fig_X_sweep_overview")


# ------------------------------- main -------------------------------
def main():
    global TITLES
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-titles", action="store_true",
                        help="drop the bold finding title (keep the subtitle line)")
    parser.add_argument("--force", action="store_true", help="plot even if a sanity check fails")
    args = parser.parse_args()
    TITLES = not args.no_titles

    A, N = analyse()
    checks = sanity_checks(N)
    print("Sanity checks vs. the earlier analysis:")
    for c in checks:
        print(f"  [{'ok' if c['ok'] else 'MISMATCH'}] {c['check']}: "
              f"actual {c['actual']}, expected {c['expected']}")
    for note in N["notes"]:
        print(f"  note: {note}")
    failed = [c for c in checks if not c["ok"]]

    example = plan_example(A)
    N["example_case_replan"] = example[-1]
    print(f"  example re-plan vs CSV: {example[-1]}")
    N["sanity_checks"] = checks
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "numbers.json").write_text(
        json.dumps(N, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"wrote {OUT_DIR / 'numbers.json'}")
    if failed and not args.force:
        raise SystemExit(f"{len(failed)} sanity check(s) failed; figures not drawn "
                         "(re-run with --force to plot anyway)")

    written = []
    for fn in (fig_a, fig_b, fig_c, fig_e, fig_x):
        written += fn(A, N)
    written += fig_d(A, N, example)
    for p in written:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
