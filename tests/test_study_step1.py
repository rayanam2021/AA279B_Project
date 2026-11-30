"""Tests for the Step 1 study code: case filtering, node sampling, B&B logging.

Run:  .venv/bin/python -m pytest tests/test_study_step1.py -q
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cwsim import propagate_cw_with_impulses  # noqa: E402
from study.config import load, scp_config  # noqa: E402
from study.methods import plan  # noqa: E402
from study.scenario import (Case, all_cases, build_case, min_separation_at,  # noqa: E402
                            node_times, sep_at_delay, valid_cases)
from study.sweep import run_case  # noqa: E402

CFG = load()


def test_grid_size_matches_config():
    s = CFG["sweep"]
    assert len(all_cases(CFG)) == len(s["theta_deg"]) * len(s["dv_mag_m_s"]) * len(s["delay_orbits"])


def test_disturbance_direction_convention():
    # theta = 90 deg is a pure +along-track kick of the perturbed satellite.
    chief, sats, td, tf = build_case(CFG, Case(90.0, 0.1, 0.5))
    hit = next(s for s in sats if s.name == CFG["scenario"]["perturbed"])
    t, dv = hit.impulses[0]
    assert t == 0.0
    np.testing.assert_allclose(dv, [0.0, 0.1, 0.0], atol=1e-15)
    assert tf - td == pytest.approx(CFG["scenario"]["recovery_orbits"] * chief.period)


def test_unperturbed_formation_is_equilibrium():
    # Zero-magnitude kick: along-track offsets are CW equilibria, separation stays = spacing.
    chief, sats, td, tf = build_case(CFG, Case(0.0, 0.0, 1.0))
    times = np.linspace(0, tf, 200)
    assert min_separation_at(chief, sats, times) == pytest.approx(CFG["scenario"]["spacing_m"], rel=1e-12)


def test_valid_cases_excludes_exactly_start_in_koz():
    cases = all_cases(CFG)[:40]
    kept, dropped = valid_cases(CFG, cases)
    assert len(kept) + len(dropped) == len(cases)
    d_min = CFG["planner"]["d_min"]
    assert all(sep_at_delay(CFG, c) >= d_min for c in kept)
    assert all(sep_at_delay(CFG, c) < d_min for c in dropped)


def test_node_times_match_planner_grid():
    chief, sats, td, tf = build_case(CFG, Case(30.0, 0.1, 0.5))
    t = node_times(CFG, td, tf)
    assert t[0] == pytest.approx(td) and t[-1] == pytest.approx(tf)
    assert np.allclose(np.diff(t), np.diff(t)[0])
    assert abs(np.diff(t)[0] - CFG["planner"]["dt"]) < CFG["planner"]["dt"] / 2


def test_node_separation_never_below_fine_separation():
    # Nodes are a subset of the recovery window, so the node minimum is >= the dense minimum.
    row, _ = run_case(CFG, "convex", Case(30.0, 0.1, 0.5))
    assert row["min_sep_nodes"] >= row["min_sep_fine"] - 1e-6


@pytest.mark.parametrize("case", [Case(30.0, 0.1, 0.5), Case(20.0, 0.15, 0.25), Case(60.0, 0.05, 0.75)])
def test_branch_and_bound_matches_brute_force(case):
    """B&B with pruning returns the same optimum as solving every assignment."""
    chief, sats, td, tf = build_case(CFG, case)
    cfg = scp_config(CFG)
    p = CFG["scenario"]["perturbed"]
    pruned = plan("scp_reslot", chief, sats, td, tf, cfg, p, prune=True)
    chief, sats, td, tf = build_case(CFG, case)
    brute = plan("scp_reslot", chief, sats, td, tf, cfg, p, prune=False)
    assert pruned.total_dv == pytest.approx(brute.total_dv, rel=1e-4)
    s = pruned.search
    assert s["n_assignments"] == math.factorial(CFG["scenario"]["n_sats"])
    assert brute.search["n_explored"] == brute.search["n_bounded"]
    assert s["n_explored"] + s["n_pruned"] == s["n_bounded"]
    assert s["n_scp_solves"] + s["n_koz_free_exact"] == s["n_explored"]


def test_planned_burns_reach_slots():
    # Terminal state after the planned burns equals the assigned slot (CW).
    chief, sats, td, tf = build_case(CFG, Case(30.0, 0.1, 0.5))
    pl = plan("scp_reslot", chief, sats, td, tf, scp_config(CFG), CFG["scenario"]["perturbed"])
    for i, s in enumerate(sats):
        x = propagate_cw_with_impulses(s.x0, chief.mean_motion, np.array([tf + 1e-6]),
                                       list(s.impulses) + pl.burns[s.name])[0]
        np.testing.assert_allclose(x[:3], sats[pl.assignment[i]].x0[:3], atol=1e-3)
        np.testing.assert_allclose(x[3:], 0.0, atol=1e-6)
