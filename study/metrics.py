"""Consistent metric definitions shared by every step.

Denominator: every case kept by scenario.valid_cases (start-in-KOZ cases are
excluded). A case whose solve fails still counts in the denominator: it is
"not converged" and is excluded only from the dv statistics.

KOZ violation ("collision"): minimum pairwise separation < d_min over the
recovery window [t_delay, tf], sampled every planner.check_dt s ("fine") or
only at the burn nodes ("nodes").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .methods import LABELS


def _pct(x) -> float:
    return 100.0 * float(np.mean(x)) if len(x) else float("nan")


def method_table(dfs: dict[str, pd.DataFrame], ref: str = "convex") -> pd.DataFrame:
    """One row per method: dv stats, KOZ violation %, convergence %."""
    keys = ["theta_deg", "dv_mag", "delay_orbits"]
    ref_dv = dfs[ref].set_index(keys)["total_dv"] if ref in dfs else None
    rows = []
    for m, df in dfs.items():
        ok = df["status"].eq("ok")
        dv = df.loc[ok, "total_dv"]
        conv = ok & df["converged"].fillna(False).astype(bool)
        row = {
            "method": m, "label": LABELS.get(m, m), "n_cases": len(df),
            "n_failed": int((~ok).sum()),
            "converged_pct": _pct(conv),
            "dv_mean": dv.mean(), "dv_median": dv.median(), "dv_p95": dv.quantile(0.95),
            "max_sat_dv_median": df.loc[ok, "max_sat_dv"].median(),
            "koz_viol_fine_pct": _pct(df["koz_viol_fine"].where(ok, True).astype(bool)),
            "koz_viol_nodes_pct": _pct(df["koz_viol_nodes"].where(ok, True).astype(bool)),
            "reslotted_pct": _pct(df["reslotted"].where(ok, False).astype(bool)),
        }
        if ref_dv is not None:
            r = df.loc[ok].set_index(keys)["total_dv"] / ref_dv
            r = r.dropna()
            row["dv_mean_vs_ref_pct"] = 100 * (dv.mean() / ref_dv.loc[r.index].mean() - 1)
            row["premium_median_pct"] = 100 * (r.median() - 1)
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, cols: dict[str, str], fmt: dict[str, str] | None = None) -> str:
    """Render selected columns as a GitHub markdown table."""
    fmt = fmt or {}
    head = "| " + " | ".join(cols.values()) + " |"
    sep = "|" + "|".join("---" if i == 0 else "---:" for i in range(len(cols))) + "|"
    lines = [head, sep]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("–" if np.isnan(v) else format(v, fmt.get(c, ".3f")))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


METRIC_COLS = {
    "label": "Method", "n_cases": "N", "dv_mean": "Mean ΔV [m/s]", "dv_median": "Median ΔV [m/s]",
    "dv_p95": "P95 ΔV [m/s]", "dv_mean_vs_ref_pct": "Mean ΔV vs convex [%]",
    "premium_median_pct": "Median per-case premium [%]",
    "koz_viol_fine_pct": "KOZ violated, 10 s grid [%]", "koz_viol_nodes_pct": "KOZ violated, nodes [%]",
    "converged_pct": "Converged [%]", "reslotted_pct": "Re-slotted [%]",
}
METRIC_FMT = {"n_cases": "d", "dv_mean": ".4f", "dv_median": ".4f", "dv_p95": ".4f",
              "dv_mean_vs_ref_pct": "+.1f", "premium_median_pct": "+.1f",
              "koz_viol_fine_pct": ".1f", "koz_viol_nodes_pct": ".1f",
              "converged_pct": ".1f", "reslotted_pct": ".1f"}
