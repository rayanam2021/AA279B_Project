"""Step 4 error models and closed-loop consistency.

Run:  .venv/bin/python -m pytest tests/test_montecarlo.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from study.config import load, with_overrides  # noqa: E402
from study.scenario import Case  # noqa: E402
from study.step4 import execute, nav_estimate, run_one  # noqa: E402

CFG = load()
S4 = CFG["step4"]


def test_execution_error_statistics():
    rng = np.random.default_rng(0)
    dv = np.array([0.0, 0.1, 0.02])
    out = np.array([execute(rng, dv, S4) for _ in range(20000)])
    mag = np.linalg.norm(out, axis=1) / np.linalg.norm(dv)
    assert mag.mean() == pytest.approx(1.0, abs=5e-4)
    assert mag.std() == pytest.approx(S4["exec_sigma_mag"], rel=0.05)
    cosang = out @ dv / (np.linalg.norm(out, axis=1) * np.linalg.norm(dv))
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    # two perpendicular N(0, s) axes -> Rayleigh angle with mean s*sqrt(pi/2)
    assert ang.mean() == pytest.approx(S4["exec_sigma_point_deg"] * np.sqrt(np.pi / 2), rel=0.05)


def test_zero_burn_stays_zero():
    assert np.all(execute(np.random.default_rng(1), np.zeros(3), S4) == 0)


def test_navigation_error_statistics():
    rng = np.random.default_rng(2)
    x = np.arange(6.0)
    e = np.array([nav_estimate(rng, x, S4) - x for _ in range(20000)])
    np.testing.assert_allclose(e.mean(axis=0), 0, atol=3 * S4["nav_sigma_pos_m"] / np.sqrt(20000))
    np.testing.assert_allclose(e[:, :3].std(axis=0), S4["nav_sigma_pos_m"], rtol=0.05)
    np.testing.assert_allclose(e[:, 3:].std(axis=0), S4["nav_sigma_vel_m_s"], rtol=0.05)


@pytest.mark.parametrize("mode", ["open", "closed"])
def test_error_free_two_body_hits_slot_without_overhead(mode):
    """No errors + two-body truth + curvilinear mapping: CW plans are consistent."""
    cfg = with_overrides(CFG, "step4", truth_model="two_body", slot_target="cw",
                         nav_sigma_pos_m=0.0, nav_sigma_vel_m_s=0.0, exec_sigma_mag=0.0,
                         exec_sigma_point_deg=0.0)
    r = run_one(cfg, Case(90.0, 0.2, 1.0), "convex", mode, 0, 0, 0.39967)
    assert r["dv_overhead_pct"] == pytest.approx(0.0, abs=0.5)
    assert r["term_pos_err_m"] < (0.5 if mode == "open" else 0.01)
