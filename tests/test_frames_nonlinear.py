"""Frame transforms and nonlinear propagator (Step 3).

Run:  .venv/bin/python -m pytest tests/test_frames_nonlinear.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cwsim import CircularOrbit, cw_stm  # noqa: E402
from cwsim.frames import (curvilinear_to_eci, deputy_local_dcm, eci_to_curvilinear,  # noqa: E402
                          eci_to_relative, eci_to_relative_general, lvlh_angular_velocity,
                          relative_to_eci, relative_to_eci_general)
from cwsim.nonlinear import ForceModel, phased_state, propagate  # noqa: E402

CHIEF = CircularOrbit(altitude=550e3, inclination=np.radians(51.6), raan=0.3, arg_lat0=0.7)
R0, V0 = CHIEF.state_eci(0.0)
N = CHIEF.mean_motion
STATES = [np.array([100.0, -1000.0, 30.0, 0.05, -0.2, 0.01]),
          np.array([-5.0, 3443.0, 0.0, -0.0001, 0.2, 0.0]),
          np.array([0.0, 0.0, 180.0, 0.0, 0.0, 0.2])]


@pytest.mark.parametrize("x", STATES)
def test_rectilinear_round_trip(x):
    r, v = relative_to_eci_general(x, R0, V0)
    np.testing.assert_allclose(eci_to_relative_general(r, v, R0, V0), x, atol=1e-9)


@pytest.mark.parametrize("x", STATES)
def test_rectilinear_round_trip_with_j2_frame_rate(x):
    a = ForceModel(j2=True).accel(R0, V0)
    r, v = relative_to_eci_general(x, R0, V0, a)
    np.testing.assert_allclose(eci_to_relative_general(r, v, R0, V0, a), x, atol=1e-9)


def test_general_matches_circular_transform_for_circular_chief():
    for x in STATES:
        r1, v1 = relative_to_eci(x, R0, V0, N)
        r2, v2 = relative_to_eci_general(x, R0, V0)
        np.testing.assert_allclose(r1, r2, atol=1e-9)
        np.testing.assert_allclose(v1, v2, atol=1e-12)
        np.testing.assert_allclose(eci_to_relative(r1, v1, R0, V0, N), x, atol=1e-9)


def test_frame_rate_two_body_is_mean_motion():
    w = lvlh_angular_velocity(R0, V0)
    np.testing.assert_allclose(w, [0.0, 0.0, N], atol=1e-15)


@pytest.mark.parametrize("x", STATES)
def test_curvilinear_round_trip(x):
    r, v = curvilinear_to_eci(x, R0, V0)
    np.testing.assert_allclose(eci_to_curvilinear(r, v, R0, V0), x, atol=1e-8)


def test_phased_satellite_is_curvilinear_equilibrium():
    """A satellite d ahead on the chief's orbit is (0, d, 0, 0, 0, 0) curvilinear,
    while its rectilinear radial coordinate is -d^2/(2r)."""
    for d in (-1000.0, 1000.0, 3443.0):
        y = phased_state(R0, V0, d)
        np.testing.assert_allclose(eci_to_curvilinear(y[:3], y[3:], R0, V0), [0, d, 0, 0, 0, 0], atol=1e-7)
        rect = eci_to_relative_general(y[:3], y[3:], R0, V0)
        assert rect[0] == pytest.approx(-d**2 / (2 * CHIEF.radius), rel=1e-3)


def test_deputy_local_frame_is_orthonormal_and_reduces_to_lvlh():
    from cwsim.frames import lvlh_dcm
    np.testing.assert_allclose(deputy_local_dcm(R0, R0, V0), lvlh_dcm(R0, V0), atol=1e-14)
    y = phased_state(R0, V0, 3000.0)
    D = deputy_local_dcm(y[:3], R0, V0)
    np.testing.assert_allclose(D.T @ D, np.eye(3), atol=1e-14)


def test_two_body_energy_conserved():
    m = ForceModel(j2=False)
    tr = propagate(m, np.r_[R0, V0], 0.0, 3 * CHIEF.period)
    Y = tr(np.linspace(0, 3 * CHIEF.period, 500))
    E = m.energy(Y[:, :3], Y[:, 3:])
    assert np.ptp(E) / abs(E[0]) < 1e-10


def test_j2_energy_with_j2_potential_conserved():
    m = ForceModel(j2=True)
    tr = propagate(m, np.r_[R0, V0], 0.0, 3 * CHIEF.period)
    Y = tr(np.linspace(0, 3 * CHIEF.period, 500))
    assert np.ptp(m.energy(Y[:, :3], Y[:, 3:])) / abs(m.energy(R0, V0)[0]) < 1e-10


def test_two_body_circular_orbit_matches_analytic():
    m = ForceModel(j2=False)
    t = 2.3 * CHIEF.period
    y = propagate(m, np.r_[R0, V0], 0.0, t)(t)[0]
    np.testing.assert_allclose(y[:3], CHIEF.state_eci(t)[0], atol=1e-3)


def test_small_separation_matches_cw_stm():
    """10 m-scale relative motion: nonlinear two-body agrees with the CW STM to < 1 mm."""
    m = ForceModel(j2=False)
    x0 = np.array([2.0, 10.0, 1.0, 0.001, -0.004, 0.0005])
    T = CHIEF.period
    yd = propagate(m, np.concatenate(relative_to_eci_general(x0, R0, V0)), 0.0, T)(T)[0]
    yc = propagate(m, np.r_[R0, V0], 0.0, T)(T)[0]
    x = eci_to_relative_general(yd[:3], yd[3:], yc[:3], yc[3:])
    np.testing.assert_allclose(x[:3], (cw_stm(N, T) @ x0)[:3], atol=1e-3)


def test_impulse_applied_at_burn_time():
    m = ForceModel(j2=False)
    dv = np.array([0.0, 0.0, 0.1])
    tb = 1000.0
    tr = propagate(m, np.r_[R0, V0], 0.0, 2000.0, [(tb, dv)])
    pre = propagate(m, np.r_[R0, V0], 0.0, tb)(tb)[0]
    np.testing.assert_allclose(tr(tb)[0][3:], pre[3:] + dv, atol=1e-9)
