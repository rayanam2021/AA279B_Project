"""Objective formulations (Step 2): sum, min-max (epigraph) and hybrid.

Run:  .venv/bin/python -m pytest tests/test_objectives.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cwsim.scp import _assignment_lower_bound  # noqa: E402
from study.config import load, scp_config  # noqa: E402
from study.methods import plan  # noqa: E402
from study.scenario import Case, build_case  # noqa: E402

CFG = load()
P = CFG["scenario"]["perturbed"]
CASE = Case(30.0, 0.1, 0.5)   # keep-out binds; worst fixed-slot premium in the sweep


def _plan(method, **w):
    chief, sats, td, tf = build_case(CFG, CASE)
    return plan(method, chief, sats, td, tf, scp_config(CFG, **w), P)


def test_default_weights_reproduce_sum_objective():
    p = _plan("scp_all")
    assert p.objective == pytest.approx(p.total_dv + p.slack_max, rel=1e-12)


def test_objective_value_matches_epigraph_definition():
    eps, lam = 1e-3, 2.0
    for w in (dict(w_sum=eps, w_balance=1.0), dict(w_sum=1.0, w_balance=lam)):
        p = _plan("scp_reslot", **w)
        expect = w["w_sum"] * p.total_dv + w["w_balance"] * max(p.per_sat_dv.values()) + p.slack_max
        assert p.objective == pytest.approx(expect, rel=1e-9)


def test_minmax_lowers_worst_satellite_and_stays_safe():
    s = _plan("scp_all")
    m = _plan("scp_all", w_sum=1e-3, w_balance=1.0)
    assert max(m.per_sat_dv.values()) < 0.9 * max(s.per_sat_dv.values())
    assert m.total_dv >= s.total_dv * (1 - 1e-3)      # sum is the total-dv optimum (local, SCP)
    assert m.min_sep_recovery >= CFG["planner"]["d_min"]
    assert m.converged


def test_minmax_without_tiebreak_wastes_fuel_but_same_max():
    """eps = 0 is degenerate: the satellites below the max can burn freely."""
    m = _plan("scp_all", w_sum=1e-3, w_balance=1.0)
    m0 = _plan("scp_all", w_sum=0.0, w_balance=1.0)
    assert max(m0.per_sat_dv.values()) == pytest.approx(max(m.per_sat_dv.values()), rel=5e-3)
    assert m0.total_dv >= m.total_dv - 1e-6


def test_hybrid_is_between_sum_and_minmax():
    s = _plan("scp_all")
    h = _plan("scp_all", w_sum=1.0, w_balance=1.0)
    m = _plan("scp_all", w_sum=1e-3, w_balance=1.0)
    tol = 1e-3
    assert s.total_dv - tol <= h.total_dv <= m.total_dv + tol
    assert max(m.per_sat_dv.values()) - tol <= max(h.per_sat_dv.values()) <= max(s.per_sat_dv.values()) + tol


def test_assignment_lower_bound_uses_weights():
    cost = np.array([[0.0, 0.3, 0.6], [0.2, 0.1, 0.4], [0.5, 0.3, 0.0]])
    perm = (1, 0, 2)
    c = np.array([0.3, 0.2, 0.0])
    cfg = scp_config(CFG, w_sum=0.5, w_balance=2.0)
    assert _assignment_lower_bound(cost, perm, cfg, 0.0) == pytest.approx(0.5 * c.sum() + 2.0 * c.max())


@pytest.mark.parametrize("w", [dict(w_sum=1e-3, w_balance=1.0), dict(w_sum=1.0, w_balance=1.0)])
def test_reslot_bnb_exact_under_balancing(w):
    """Pruning stays exact for min-max / hybrid (bound is monotone in every f_i)."""
    chief, sats, td, tf = build_case(CFG, CASE)
    cfg = scp_config(CFG, **w)
    a = plan("scp_reslot", chief, sats, td, tf, cfg, P, prune=True)
    chief, sats, td, tf = build_case(CFG, CASE)
    b = plan("scp_reslot", chief, sats, td, tf, cfg, P, prune=False)
    assert a.objective == pytest.approx(b.objective, rel=1e-4)
