"""Recovery methods compared across the study. Each returns a cwsim RecoveryPlan.

    cw          closed-form two-impulse CW transfer, perturbed satellite only
    convex      minimum-dv SOCP without keep-out, perturbed satellite only
                (the keep-out-free lower bound for every fixed-slot method)
    scp_sat2    SCP with keep-out, fixed slots, only the perturbed sat burns
    scp_all     SCP with keep-out, fixed slots, all satellites may burn  (new arm)
    scp_reslot  SCP with keep-out + branch-and-bound slot reassignment, all burn

The objective (sum / min-max / hybrid) is set through the ScpConfig weights
passed in (see study/step2.py); the closed-form `cw` ignores it.
"""
from __future__ import annotations

from cwsim.scp import ScpConfig, baseline_two_impulse_plan, convex_guess, plan_recovery

# name -> plan_recovery keyword arguments (None for closed-form baselines)
SPECS: dict[str, dict | None] = {
    "cw": None,
    "convex": dict(allow_reslot=False, collision_avoidance=False, controlled="perturbed"),
    "scp_sat2": dict(allow_reslot=False, controlled="perturbed"),
    "scp_all": dict(allow_reslot=False, controlled=None),
    "scp_reslot": dict(allow_reslot=True, controlled=None),
}

LABELS = {
    "cw": "Two-impulse CW",
    "convex": "Convex (no KOZ)",
    "scp_sat2": "SCP, fixed slots, Sat-2 burns",
    "scp_all": "SCP, fixed slots, all burn",
    "scp_reslot": "SCP + re-slotting",
}


def plan(method: str, chief, sats, td: float, tf: float, scp_cfg: ScpConfig,
         perturbed: str, prune: bool = True, slots=None):
    spec = SPECS[method]
    if spec is None:
        return baseline_two_impulse_plan(chief, sats, perturbed, td, tf, scp_cfg)
    kw = dict(spec)
    if kw.get("controlled") == "perturbed":
        kw["controlled"] = [perturbed]
    if kw.get("collision_avoidance", True):
        kw["initial_guess"] = convex_guess   # same warm start as the legacy sweep
    return plan_recovery(chief, sats, td, tf, scp_cfg, prune=prune, slots=slots, **kw)
