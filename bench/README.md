# Raspberry Pi benchmark (processor-in-the-loop)

Times the three planners (single convex solve, SCP with fixed slots, SCP with
branch-and-bound re-slotting) on a fixed set of representative cases,
single-threaded. The cases are in `cases.json`, which `python -m study.step5`
regenerates from the laptop sweep. They span the full range of SCP and
re-slotting solve times.

> Status: not yet run on Raspberry Pi hardware. The laptop numbers and the
> scaled embedded estimate are in `results/step5/`.

## Setup (Raspberry Pi 4 or 5, 64-bit Raspberry Pi OS)

```bash
# 1. 64-bit OS check: must print aarch64
uname -m

# 2. System packages (BLAS for numpy/scipy; build tools only needed if a wheel is missing)
sudo apt update
sudo apt install -y python3-venv python3-dev libopenblas-dev git

# 3. Copy the repository (or just the cwsim/ and bench/ folders)
git clone <repo-url> AA279B_Project && cd AA279B_Project

# 4. Virtual environment with the pinned solver stack
python3 -m venv .venv-pi
. .venv-pi/bin/activate
pip install --upgrade pip
pip install -r bench/requirements-pi.txt

# 5. Optional, for stable timings: performance governor, no other load
sudo apt install -y cpufrequtils && sudo cpufreq-set -g performance

# 6. Run (about 5-15 min on a Pi 5)
python3 bench/pi_benchmark.py
```

Outputs `bench/results_<hostname>.json` and `.csv`, with per-run wall times,
SCP iteration counts, the ΔV (check it matches the laptop's) and host and
version info. Send the JSON back and it can be compared directly with
`results/step5/timing_cases.csv`.

## Notes

- If `pip` falls back to building `clarabel` or `scs` from source, install
  Rust (`curl https://sh.rustup.rs -sSf | sh`) and `cmake`, then retry.
- Watch thermals: a Pi 5 without a cooler throttles under sustained load.
  `vcgencmd measure_temp` and `vcgencmd get_throttled` should report no throttling.
- `--solver ECOS` runs the alternative solver (`pip install ecos==2.0.14`).
- Timings include CVXPY problem construction and compilation. That's a
  conservative upper bound: flight code would use a code-generated solver
  (e.g. CVXPYgen) with no Python overhead, so it would be closer to the
  "solver only" column in the Step 5 report.
