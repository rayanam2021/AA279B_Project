"""Nonlinear absolute-orbit propagation for validating CW plans.

Force model (ECI, Earth's spin axis = z):
    two-body  a = -mu r / |r|^3
    J2        a = -(3/2) J2 mu R^2 / r^5 * [x(1 - 5z^2/r^2), y(1 - 5z^2/r^2), z(3 - 5z^2/r^2)]
    drag      a = -(1/2) rho(h) (Cd A / m) |v_rel| v_rel,  v_rel = v - omega_E x r,
              rho(h) = rho0 exp(-(h - h0) / H)   (exponential atmosphere, optional)

Integration: scipy DOP853 (8th-order Dormand-Prince) with tight tolerances,
restarted at every impulse. Impulses are given in the chief's LVLH axes (as the
planner produces them) and rotated to ECI with the *nonlinear* chief's LVLH
frame at the burn time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .constants import MU_EARTH, OMEGA_EARTH, R_EARTH
from .frames import lvlh_dcm

J2_EARTH = 1.08262668e-3


@dataclass(frozen=True)
class ForceModel:
    j2: bool = True
    drag: bool = False
    mu: float = MU_EARTH
    r_e: float = R_EARTH
    j2_coef: float = J2_EARTH
    rho0: float = 5.0e-13      # density at h0 [kg/m^3]
    h0: float = 550e3          # reference altitude [m]
    scale_height: float = 60e3  # [m]
    ballistic: float = 0.022   # Cd * A / m [m^2/kg]
    rtol: float = 1e-12
    atol: float = 1e-8

    def accel(self, r: np.ndarray, v: np.ndarray | None = None) -> np.ndarray:
        """Acceleration for position(s) r (..., 3) [m] and velocity v [m/s]."""
        r = np.asarray(r, dtype=float)
        rn2 = np.sum(r * r, axis=-1, keepdims=True)
        rn = np.sqrt(rn2)
        a = -self.mu * r / (rn2 * rn)
        if self.j2:
            z2 = (r[..., 2:3] ** 2) / rn2
            k = -1.5 * self.j2_coef * self.mu * self.r_e**2 / (rn2 * rn2 * rn)
            fac = np.concatenate([1 - 5 * z2, 1 - 5 * z2, 3 - 5 * z2], axis=-1)
            a = a + k * r * fac
        if self.drag and v is not None:
            w = np.array([0.0, 0.0, OMEGA_EARTH])
            v_rel = np.asarray(v) - np.cross(w, r)
            rho = self.rho0 * np.exp(-(rn - self.r_e - self.h0) / self.scale_height)
            a = a - 0.5 * rho * self.ballistic * np.linalg.norm(v_rel, axis=-1, keepdims=True) * v_rel
        return a

    def energy(self, r: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Specific mechanical energy incl. the J2 potential (conserved without drag)."""
        r, v = np.atleast_2d(r), np.atleast_2d(v)
        rn = np.linalg.norm(r, axis=1)
        u = -self.mu / rn
        if self.j2:
            s2 = (r[:, 2] / rn) ** 2
            u = u + self.mu * self.j2_coef * self.r_e**2 / (2 * rn**3) * (3 * s2 - 1)
        return 0.5 * np.sum(v * v, axis=1) + u

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        return np.concatenate([y[3:], self.accel(y[:3], y[3:])])


@dataclass
class Trajectory:
    """Piecewise dense output of one spacecraft: state(t) for t in [t0, tf]."""
    segments: list  # [(t_start, t_end, OdeSolution)]

    def __call__(self, t) -> np.ndarray:
        """(len(t), 6) states. At a burn time the post-burn state is returned."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.empty((len(t), 6))
        starts = np.array([s[0] for s in self.segments])
        idx = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(self.segments) - 1)
        for k in np.unique(idx):
            m = idx == k
            out[m] = self.segments[k][2](t[m]).T
        return out


def propagate(model: ForceModel, y0: np.ndarray, t0: float, tf: float,
              impulses_eci: list[tuple[float, np.ndarray]] | None = None) -> Trajectory:
    """Integrate from (t0, y0) to tf with impulsive dv (ECI) at the given times."""
    burns = sorted([(float(t), np.asarray(dv, float)) for t, dv in (impulses_eci or [])
                    if t0 <= t <= tf], key=lambda b: b[0])
    y = np.asarray(y0, dtype=float).copy()
    t = t0
    segs = []
    k = 0
    while True:
        while k < len(burns) and burns[k][0] <= t + 1e-9:
            y[3:] += burns[k][1]
            k += 1
        t_next = burns[k][0] if k < len(burns) else tf
        if t_next > t + 1e-9:
            sol = solve_ivp(model.rhs, (t, t_next), y, method="DOP853", rtol=model.rtol,
                            atol=model.atol, dense_output=True)
            if not sol.success:
                raise RuntimeError(f"DOP853 failed: {sol.message}")
            segs.append((t, t_next, sol.sol))
            y = sol.y[:, -1].copy()
            t = t_next
        if k >= len(burns) and t >= tf - 1e-9:
            break
    if not segs:  # zero-length window
        sol = solve_ivp(model.rhs, (t0, t0 + 1e-6), y, method="DOP853", dense_output=True)
        segs.append((t0, t0 + 1e-6, sol.sol))
    return Trajectory(segs)


def phased_state(r_chief: np.ndarray, v_chief: np.ndarray, along_track: float) -> np.ndarray:
    """Chief state rotated about the orbit normal by along_track / |r|.

    Puts a satellite `along_track` metres ahead of the chief on the *same*
    orbit (curvilinear spacing), so an unperturbed formation stays put under
    two-body motion. The rectilinear CW offset y differs from it only by a
    radial -y^2 / (2 r) (7 cm at 1 km).
    """
    r = np.asarray(r_chief, float)
    v = np.asarray(v_chief, float)
    h = np.cross(r, v)
    k = h / np.linalg.norm(h)
    ang = along_track / np.linalg.norm(r)

    def rot(x):
        return (x * np.cos(ang) + np.cross(k, x) * np.sin(ang)
                + k * np.dot(k, x) * (1 - np.cos(ang)))
    return np.concatenate([rot(r), rot(v)])


def lvlh_to_eci_dv(r_chief: np.ndarray, v_chief: np.ndarray, dv_lvlh: np.ndarray) -> np.ndarray:
    return lvlh_dcm(r_chief, v_chief) @ np.asarray(dv_lvlh, float)


def propagate_lvlh_burns(model: ForceModel, y0: np.ndarray, t0: float, tf: float,
                         burns_lvlh: list[tuple[float, np.ndarray]], chief_traj,
                         frame: str = "deputy") -> Trajectory:
    """Integrate with impulses given in local orbital axes.

    frame="deputy": axes at the deputy's own position (cwsim.frames.deputy_local_dcm),
    consistent with curvilinear CW coordinates; frame="chief": the chief's LVLH axes.
    """
    from .frames import deputy_local_dcm
    burns = sorted([(float(t), np.asarray(dv, float)) for t, dv in burns_lvlh if t0 <= t <= tf],
                   key=lambda b: b[0])
    y = np.asarray(y0, float).copy()
    t = t0
    segs = []
    for tb, dv in burns + [(tf, None)]:
        if tb > t + 1e-9:
            tr = propagate(model, y, t, tb)
            segs += tr.segments
            y = tr(tb)[0].copy()
            t = tb
        if dv is not None and np.linalg.norm(dv) > 0:
            yc = chief_traj(tb)[0]
            D = deputy_local_dcm(y[:3], yc[:3], yc[3:]) if frame == "deputy" else lvlh_dcm(yc[:3], yc[3:])
            y[3:] += D @ dv
    if not segs:
        segs = propagate(model, y, t0, t0 + 1e-6).segments
    return Trajectory(segs)
