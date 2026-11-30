"""Sweep scenario: case grid, case construction and drift-phase geometry."""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from cwsim import CircularOrbit, along_track_formation, propagate_cw_with_impulses


@dataclass(frozen=True)
class Case:
    theta_deg: float
    dv_mag: float
    delay_orbits: float

    @property
    def key(self) -> tuple[float, float, float]:
        return (float(self.theta_deg), float(self.dv_mag), float(self.delay_orbits))

    @property
    def label(self) -> str:
        return f"th{self.theta_deg:g}_dv{self.dv_mag:g}_d{self.delay_orbits:g}"


def all_cases(cfg: dict) -> list[Case]:
    s = cfg["sweep"]
    return [Case(float(t), float(m), float(d))
            for t, m, d in itertools.product(s["theta_deg"], s["dv_mag_m_s"], s["delay_orbits"])]


def chief_orbit(cfg: dict) -> CircularOrbit:
    sc = cfg["scenario"]
    return CircularOrbit(altitude=sc["altitude_m"], inclination=np.radians(sc["inclination_deg"]))


def disturbance(case: Case) -> np.ndarray:
    th = np.radians(case.theta_deg)
    return case.dv_mag * np.array([np.cos(th), np.sin(th), 0.0])


def build_case(cfg: dict, case: Case):
    """(chief, sats, t_delay, tf) for one case; matches the legacy sweep exactly."""
    sc = cfg["scenario"]
    chief = chief_orbit(cfg)
    sats = along_track_formation(spacing=sc["spacing_m"], count=sc["n_sats"])
    next(s for s in sats if s.name == sc["perturbed"]).add_impulse(0.0, disturbance(case))
    td = case.delay_orbits * chief.period
    tf = td + sc["recovery_orbits"] * chief.period
    return chief, sats, td, tf


def min_separation_at(chief, sats, times: np.ndarray, extra_burns: dict | None = None) -> float:
    """Minimum pairwise separation [m] over `times` under CW (impulses included)."""
    extra_burns = extra_burns or {}
    pos = [propagate_cw_with_impulses(s.x0, chief.mean_motion, np.asarray(times),
                                      list(s.impulses) + list(extra_burns.get(s.name, [])))[:, :3]
           for s in sats]
    return float(min(np.linalg.norm(a - b, axis=1).min()
                     for a, b in itertools.combinations(pos, 2)))


def sep_at_delay(cfg: dict, case: Case) -> float:
    chief, sats, td, _ = build_case(cfg, case)
    return min_separation_at(chief, sats, np.array([td]))


def valid_cases(cfg: dict, cases: list[Case] | None = None) -> tuple[list[Case], list[Case]]:
    """Split into (kept, excluded): excluded = inside a keep-out at t_delay."""
    cases = all_cases(cfg) if cases is None else cases
    if not cfg["sweep"].get("exclude_start_in_koz", True):
        return list(cases), []
    d_min = cfg["planner"]["d_min"]
    keep, drop = [], []
    for c in cases:
        (keep if sep_at_delay(cfg, c) >= d_min else drop).append(c)
    return keep, drop


def node_times(cfg: dict, td: float, tf: float) -> np.ndarray:
    """Burn-node times t_delay + k*dt on the planner grid (same rounding as cwsim.scp)."""
    horizon = tf - td
    n_steps = max(2, int(round(horizon / cfg["planner"]["dt"])))
    return td + np.arange(n_steps + 1) * horizon / n_steps
