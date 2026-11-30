"""Reconcile the slide numbers with the legacy sweep CSVs (my_trade_studies/results).

Recomputes each slide claim with every candidate denominator, using the same
helper functions that produced the slide numbers (make_slide_figures.analyse,
keepout_filter_check), so the provenance of each figure is explicit.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .config import ROOT


def reconcile() -> tuple[pd.DataFrame, dict]:
    sys.path.insert(0, str(ROOT / "my_trade_studies"))
    from keepout_filter_check import best_of_starts, drift_min_separation  # noqa: E402
    from make_slide_figures import analyse  # noqa: E402

    A, _ = analyse()
    S, keys, lb = A["S"], A["keys"], A["lb"]
    d_min = 200.0
    end_in = ~A["valid"]
    min_drift, _ = drift_min_separation(keys)
    any_in = min_drift < d_min
    best = best_of_starts(A)
    cheap = (A["fx"] / lb <= 3.0) & (A["sw"] / lb <= 3.0)
    sets = {
        "grid θ≤170 (360)": np.ones(len(keys), bool),
        "clear at t_delay (340)": ~end_in,
        "clear during whole drift (336)": ~any_in,
        "slide set: drift-clear and SCP ≤ 3× bound (333)": ~any_in & cheap,
    }
    conv_unsafe = S["lb"].num("min_sep_recovery") < d_min
    cw_unsafe = S["cw"].num("min_sep_recovery") < d_min
    ff_conv = S["fixed_free"].flag("converged") & (S["fixed_free"].text("status") == "ok")
    swapped = S["swap"].flag("reslotted")

    rows = []
    for name, m in sets.items():
        b = m & conv_unsafe
        rows.append({
            "case set": name, "N": int(m.sum()),
            "convex KOZ violations": f"{int(b.sum())} ({100 * b.sum() / m.sum():.1f}%)",
            "CW KOZ violations": f"{int((m & cw_unsafe).sum())} ({100 * (m & cw_unsafe).sum() / m.sum():.1f}%)",
            "convex KOZ viol. / 360": f"{100 * b.sum() / 360:.1f}%",
            "free-drift SCP converged": int((m & ff_conv).sum()),
            "re-slotted (% of N)": f"{100 * (m & swapped).sum() / m.sum():.1f}%",
            "mean premium SCP fixed, binding [%]": round(100 * float(np.nanmean(A['fx'][b] / lb[b] - 1)), 1),
            "mean premium SCP+reslot, binding [%]": round(100 * float(np.nanmean(A['sw'][b] / lb[b] - 1)), 1),
            "median premium SCP fixed, binding [%]": round(100 * float(np.nanmedian(A['fx'][b] / lb[b] - 1)), 1),
            "median premium SCP+reslot, binding [%]": round(100 * float(np.nanmedian(A['sw'][b] / lb[b] - 1)), 1),
        })
    table = pd.DataFrame(rows)
    m333 = sets["slide set: drift-clear and SCP ≤ 3× bound (333)"]
    facts = {
        "n333": int(m333.sum()),
        "conv_viol_333": int((m333 & conv_unsafe).sum()),
        "cw_viol_333": int((m333 & cw_unsafe).sum()),
        "cw_viol_360": int(cw_unsafe.sum()),
        "ff_conv_333": int((m333 & ff_conv).sum()),
        "dropped_by_3x": [tuple(map(float, keys[i])) for i in np.flatnonzero(~any_in & ~cheap)],
        "inputs": {k: p.name for k, p in A["paths"].items()},
    }
    return table, facts


def legacy_vs_fresh(fresh: dict[str, pd.DataFrame], legacy_dir, files: dict) -> pd.DataFrame:
    """Per-case agreement of the fresh re-run with the legacy CSV of the same method."""
    pairs = {"convex": "lb", "cw": "cw", "scp_sat2": "fixed", "scp_reslot": "swap"}
    keys = ["theta_deg", "dv_mag", "delay_orbits"]
    rows = []
    for m, lab in pairs.items():
        if m not in fresh:
            continue
        old = pd.read_csv(legacy_dir / files[lab]).set_index(keys)
        new = fresh[m].set_index(keys)
        idx = new.index.intersection(old.index)
        d = (new.loc[idx, "total_dv"] - old.loc[idx, "total_dv"]).abs()
        rel = d / old.loc[idx, "total_dv"].abs().clip(lower=1e-9)
        same_assign = (new.loc[idx, "assignment"].astype(str) == old.loc[idx, "assignment"].astype(str))
        same_koz = (new.loc[idx, "koz_viol_fine"].astype(bool) == ~old.loc[idx, "koz_ok"].astype(bool))
        rows.append({"method": m, "legacy file": files[lab], "cases compared": len(idx),
                     "max |ΔV diff| [m/s]": d.max(), "cases >0.1% ΔV diff": int((rel > 1e-3).sum()),
                     "same assignment": int(same_assign.sum()), "same KOZ verdict": int(same_koz.sum())})
    return pd.DataFrame(rows)
