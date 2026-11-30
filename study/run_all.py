"""Regenerate every result in results/ from config/study.toml.

    .venv/bin/python -m study.run_all                 # everything (several hours: Step 4 dominates)
    .venv/bin/python -m study.run_all --steps 1 2     # selected steps
    .venv/bin/python -m study.run_all --reuse         # rebuild tables/figures from saved sweeps

Order: 1 (audit; also writes bench case seeds) -> 2 (objectives) -> 3 (nonlinear
validation of Step 1+2 plans) -> 4 (Monte Carlo; needs Step 1) -> 5 (timing;
run on an otherwise idle machine) -> bug-fix impact check -> contributions ->
results/SUMMARY.md.
"""
from __future__ import annotations

import argparse
import time

from . import bugfix_check, contributions, step1, step2, step3, step4, step5, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    flag = ["--reuse"] if a.reuse else []
    t0 = time.time()
    for k, mod in [(1, step1), (2, step2), (3, step3), (4, step4), (5, step5)]:
        if k in a.steps:
            print(f"\n=== Step {k} ===", flush=True)
            mod.main(flag)
    if 1 in a.steps:
        bugfix_check.main(reuse=a.reuse)
        contributions.main([])
    summary.main([])
    print(f"\nall done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
