"""Measure the effect of each documented bug fix on the headline Step 1 numbers.

B3 (polish_scp): re-run the SCP methods with ScpConfig.polish_scp=True and
compare with the legacy-behaviour sweeps in results/step1.
Output: results/step1/bugfix_polish/ (sweeps) and bugfix_effects.csv.
"""
from __future__ import annotations

import pandas as pd

from .config import load, results_dir
from .metrics import METRIC_COLS, METRIC_FMT, method_table, to_markdown
from .scenario import valid_cases
from .sweep import run_sweep

KEYS = ["theta_deg", "dv_mag", "delay_orbits"]


def main(argv=None, workers: int = 3, reuse: bool = True):
    cfg = load()
    out = results_dir(cfg, "step1")
    sub = out / "bugfix_polish"
    sub.mkdir(exist_ok=True)
    kept, _ = valid_cases(cfg)
    old, new = {}, {}
    for m in ["convex", "scp_sat2", "scp_all", "scp_reslot"]:
        old[m] = pd.read_csv(out / f"sweep_{m}.csv")
        if m == "convex":
            new[m] = old[m]
            continue
        p = sub / f"sweep_{m}.csv"
        new[m] = (pd.read_csv(p) if reuse and p.exists()
                  else run_sweep(cfg, m, kept, p, overrides=dict(polish_scp=True), workers=workers, progress=False))
    rows = []
    for m in ["scp_sat2", "scp_all", "scp_reslot"]:
        j = old[m].merge(new[m], on=KEYS, suffixes=("_old", "_new"))
        rows.append(dict(method=m,
                         dv_mean_old=j.total_dv_old.mean(), dv_mean_new=j.total_dv_new.mean(),
                         dv_max_rel_change_pct=100 * ((j.total_dv_new / j.total_dv_old) - 1).abs().max(),
                         term_err_max_old_m=j.term_pos_err_m_old.max(), term_err_max_new_m=j.term_pos_err_m_new.max(),
                         cases_err_gt_0p1m_old=int((j.term_pos_err_m_old > 0.1).sum()),
                         cases_err_gt_0p1m_new=int((j.term_pos_err_m_new > 0.1).sum()),
                         koz_viol_old=int(j.koz_viol_fine_old.sum()), koz_viol_new=int(j.koz_viol_fine_new.sum()),
                         min_sep_old=j.min_sep_fine_old.min(), min_sep_new=j.min_sep_fine_new.min(),
                         reslotted_old=int(j.reslotted_old.sum()), reslotted_new=int(j.reslotted_new.sum())))
    eff = pd.DataFrame(rows)
    eff.to_csv(out / "bugfix_effects.csv", index=False)
    tbl = method_table(new)
    (sub / "metrics_table_polished.md").write_text(to_markdown(tbl, METRIC_COLS, METRIC_FMT) + "\n")
    print(eff.T.to_string())
    return eff


if __name__ == "__main__":
    main()
