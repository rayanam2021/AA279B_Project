"""Frame transformations between ECI and the chief-centered RIC frame.

RIC (radial / in-track / cross-track, also called the Hill frame and loosely
LVLH) basis, expressed in ECI:
    x_hat = r / |r|            (radial)
    z_hat = (r x v) / |r x v|  (orbit normal / cross-track)
    y_hat = z_hat x x_hat      (along-track)
"""

from __future__ import annotations

import numpy as np


def lvlh_dcm(r_chief: np.ndarray, v_chief: np.ndarray) -> np.ndarray:
    """Rotation matrix whose columns are the LVLH basis vectors in ECI.

    Maps LVLH components to ECI: vec_eci = R @ vec_lvlh.
    """
    r = np.asarray(r_chief, dtype=float)
    v = np.asarray(v_chief, dtype=float)
    x_hat = r / np.linalg.norm(r)
    h = np.cross(r, v)
    z_hat = h / np.linalg.norm(h)
    y_hat = np.cross(z_hat, x_hat)
    return np.column_stack([x_hat, y_hat, z_hat])


def relative_to_eci(
    x_rel: np.ndarray,
    r_chief: np.ndarray,
    v_chief: np.ndarray,
    n: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert an LVLH relative state to an absolute ECI state.

    Uses the transport theorem with LVLH angular velocity omega = n * z_hat
    (exact for a circular chief orbit).
    """
    x_rel = np.asarray(x_rel, dtype=float).reshape(6)
    rho, rho_dot = x_rel[:3], x_rel[3:]
    dcm = lvlh_dcm(r_chief, v_chief)
    omega = np.array([0.0, 0.0, n])  # LVLH frame rotation rate, in LVLH axes

    r_eci = np.asarray(r_chief) + dcm @ rho
    v_eci = np.asarray(v_chief) + dcm @ (rho_dot + np.cross(omega, rho))
    return r_eci, v_eci


def eci_to_relative(
    r_dep: np.ndarray,
    v_dep: np.ndarray,
    r_chief: np.ndarray,
    v_chief: np.ndarray,
    n: float,
) -> np.ndarray:
    """Convert an absolute deputy ECI state to an LVLH relative state."""
    dcm = lvlh_dcm(r_chief, v_chief)
    omega = np.array([0.0, 0.0, n])

    rho = dcm.T @ (np.asarray(r_dep) - np.asarray(r_chief))
    rho_dot = dcm.T @ (np.asarray(v_dep) - np.asarray(v_chief)) - np.cross(omega, rho)
    return np.concatenate([rho, rho_dot])


# --------------------------------------------------------------------------
# General (non-circular / perturbed chief) transforms
# --------------------------------------------------------------------------

def lvlh_angular_velocity(
    r_chief: np.ndarray, v_chief: np.ndarray, a_chief: np.ndarray | None = None
) -> np.ndarray:
    """Angular velocity of the LVLH frame w.r.t. ECI, in LVLH axes [rad/s].

    For any chief orbit, omega = (r * a_h / h) x_hat + (h / r^2) z_hat, where
    h = |r x v| and a_h is the chief's acceleration along the orbit normal
    (zero for two-body motion, nonzero under J2). With a_chief=None the
    normal acceleration is taken as zero.
    """
    r = np.asarray(r_chief, dtype=float)
    v = np.asarray(v_chief, dtype=float)
    h_vec = np.cross(r, v)
    h = np.linalg.norm(h_vec)
    rn = np.linalg.norm(r)
    a_h = 0.0 if a_chief is None else float(np.dot(a_chief, h_vec / h))
    return np.array([rn * a_h / h, 0.0, h / rn**2])


def relative_to_eci_general(
    x_rel: np.ndarray, r_chief: np.ndarray, v_chief: np.ndarray,
    a_chief: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """LVLH (rectilinear Hill) relative state -> deputy ECI state, valid for
    any chief orbit (the frame rate comes from the chief state, not n)."""
    x_rel = np.asarray(x_rel, dtype=float).reshape(6)
    rho, rho_dot = x_rel[:3], x_rel[3:]
    dcm = lvlh_dcm(r_chief, v_chief)
    w = lvlh_angular_velocity(r_chief, v_chief, a_chief)
    return (np.asarray(r_chief) + dcm @ rho,
            np.asarray(v_chief) + dcm @ (rho_dot + np.cross(w, rho)))


def eci_to_relative_general(
    r_dep: np.ndarray, v_dep: np.ndarray, r_chief: np.ndarray, v_chief: np.ndarray,
    a_chief: np.ndarray | None = None,
) -> np.ndarray:
    """Deputy ECI state -> LVLH (rectilinear Hill) relative state, any chief orbit."""
    dcm = lvlh_dcm(r_chief, v_chief)
    w = lvlh_angular_velocity(r_chief, v_chief, a_chief)
    rho = dcm.T @ (np.asarray(r_dep) - np.asarray(r_chief))
    rho_dot = dcm.T @ (np.asarray(v_dep) - np.asarray(v_chief)) - np.cross(w, rho)
    return np.concatenate([rho, rho_dot])


# --------------------------------------------------------------------------
# Curvilinear (spherical) relative coordinates
# --------------------------------------------------------------------------
# Linearized CW dynamics hold to first order in either rectilinear or
# curvilinear relative coordinates, but for along-track separations they are
# far more accurate in curvilinear ones: a satellite d metres ahead on the
# chief's own orbit sits at curvilinear (0, d, 0) -- an exact CW equilibrium --
# whereas its rectilinear Hill position has a fictitious radial offset of
# -d^2 / (2 r) (0.86 m at 3.4 km) that CW reads as a real orbit difference.
#
#   x = |r_dep| - |r_chief|                 radial (difference of radii)
#   y = |r_chief| * phi                     along-track arc, phi = in-plane angle
#   z = |r_chief| * psi                     cross-track arc, psi = elevation
# with angles measured in the chief's LVLH frame; rates are the rotating-frame
# time derivatives (consistent with the rectilinear velocities).

def _lvlh_position(r_dep, v_dep, r_chief, v_chief, a_chief=None):
    """Deputy position P and rotating-frame velocity P_dot about Earth's centre,
    in chief LVLH axes, plus the chief radius and radial rate."""
    rho = eci_to_relative_general(r_dep, v_dep, r_chief, v_chief, a_chief)
    rc = float(np.linalg.norm(r_chief))
    rc_dot = float(np.dot(r_chief, v_chief)) / rc
    return np.array([rc, 0.0, 0.0]) + rho[:3], np.array([rc_dot, 0.0, 0.0]) + rho[3:], rc, rc_dot


def eci_to_curvilinear(r_dep, v_dep, r_chief, v_chief, a_chief=None) -> np.ndarray:
    """Deputy ECI state -> curvilinear relative state [x, y, z, xd, yd, zd]."""
    P, Pd, rc, rcd = _lvlh_position(r_dep, v_dep, r_chief, v_chief, a_chief)
    r = np.linalg.norm(P)
    rd = P @ Pd / r
    rxy2 = P[0] ** 2 + P[1] ** 2
    phi = np.arctan2(P[1], P[0])
    phid = (P[0] * Pd[1] - P[1] * Pd[0]) / rxy2
    psi = np.arcsin(P[2] / r)
    psid = (Pd[2] * r - P[2] * rd) / (r * r * np.cos(psi))
    return np.array([r - rc, rc * phi, rc * psi, rd - rcd, rcd * phi + rc * phid, rcd * psi + rc * psid])


def curvilinear_to_eci(x_curv, r_chief, v_chief, a_chief=None) -> tuple[np.ndarray, np.ndarray]:
    """Curvilinear relative state -> deputy ECI position and velocity."""
    x = np.asarray(x_curv, dtype=float).reshape(6)
    rc = float(np.linalg.norm(r_chief))
    rcd = float(np.dot(r_chief, v_chief)) / rc
    r, phi, psi = rc + x[0], x[1] / rc, x[2] / rc
    rd = rcd + x[3]
    phid = (x[4] - rcd * phi) / rc
    psid = (x[5] - rcd * psi) / rc
    cp_, sp_, cs, ss = np.cos(phi), np.sin(phi), np.cos(psi), np.sin(psi)
    P = r * np.array([cs * cp_, cs * sp_, ss])
    Pd = (rd * np.array([cs * cp_, cs * sp_, ss])
          + r * phid * np.array([-cs * sp_, cs * cp_, 0.0])
          + r * psid * np.array([-ss * cp_, -ss * sp_, cs]))
    rho = np.concatenate([P - np.array([rc, 0.0, 0.0]), Pd - np.array([rcd, 0.0, 0.0])])
    return relative_to_eci_general(rho, r_chief, v_chief, a_chief)


def deputy_local_dcm(r_dep: np.ndarray, r_chief: np.ndarray, v_chief: np.ndarray) -> np.ndarray:
    """Local radial / along-track / cross-track axes at the deputy's position
    (columns, in ECI): radial = deputy's own zenith, cross-track = the chief's
    orbit normal made orthogonal to it. The curvilinear frame's axes at the deputy."""
    x_hat = np.asarray(r_dep, float) / np.linalg.norm(r_dep)
    h = np.cross(r_chief, v_chief)
    z = h / np.linalg.norm(h)
    z_hat = z - np.dot(z, x_hat) * x_hat
    z_hat /= np.linalg.norm(z_hat)
    return np.column_stack([x_hat, np.cross(z_hat, x_hat), z_hat])
