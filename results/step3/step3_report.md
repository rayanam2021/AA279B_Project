# Step 3 — validation beyond CW

## Sanity checks

Free drift after the disturbance, nonlinear two-body vs CW STM (worst over θ ∈ {0°, 90°} and all magnitudes):

| coords | orbits | sep_cw_m | pos_err_m | vel_err_m_s |
|---|---:|---:|---:|---:|
| curvilinear | 0.50 | 1870 | 0.188 | 1.45e-04 |
| curvilinear | 1.00 | 3443 | 0.363 | 1.99e-04 |
| curvilinear | 2.00 | 6887 | 0.726 | 3.98e-04 |
| curvilinear | 3.15 | 10257 | 0.779 | 1.03e-03 |
| rectilinear | 0.50 | 1870 | 0.166 | 2.52e-04 |
| rectilinear | 1.00 | 3443 | 0.930 | 9.94e-05 |
| rectilinear | 2.00 | 6887 | 3.499 | 1.99e-04 |
| rectilinear | 3.15 | 10257 | 8.078 | 7.28e-04 |

Energy drift over 3.2 orbits (incl. J2 potential):

| model | rel_energy_drift | conserved_expected |
|---|---:|---:|
| two_body | 3.27e-12 | True |
| j2 | 3.21e-12 | True |
| j2_drag | 1.57e-06 | False |

## Validation table

| Plan | Model | N | Slot pos. err mean [m] | Slot pos. err P95 [m] | Slot vel. err mean [mm/s] | Slot vel. err P95 [mm/s] | Miss slot tol. [%] | KOZ violated (1 s) [%] | KOZ violated (nodes) [%] | Sep. < 195 m [%] | Min sep. [m] | Between-node only [count] | New vs CW plan [count] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Two-impulse CW (sum) | CW | 360 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0 | 35.0 | 34.7 | 34.2 | 0.1 | 1 | 0 |
| Two-impulse CW (sum) | Two-body | 360 | 0.169 | 0.776 | 0.068 | 0.345 | 2.2 | 35.0 | 34.7 | 34.2 | 0.2 | 1 | 0 |
| Two-impulse CW (sum) | Two-body + J2 | 360 | 5.956 | 16.138 | 8.247 | 27.863 | 92.2 | 35.3 | 35.0 | 34.4 | 0.9 | 1 | 1 |
| Two-impulse CW (sum) | J2 + drag | 360 | 5.976 | 16.178 | 8.254 | 27.891 | 92.8 | 35.3 | 35.0 | 34.4 | 0.9 | 1 | 1 |
| Convex (no KOZ) (sum) | CW | 360 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0 | 41.1 | 40.8 | 40.3 | 0.1 | 1 | 0 |
| Convex (no KOZ) (sum) | Two-body | 360 | 0.066 | 0.264 | 0.056 | 0.265 | 0.0 | 41.1 | 40.8 | 40.3 | 0.0 | 1 | 0 |
| Convex (no KOZ) (sum) | Two-body + J2 | 360 | 2.777 | 6.105 | 2.717 | 6.133 | 93.1 | 41.1 | 41.1 | 40.6 | 1.5 | 0 | 1 |
| Convex (no KOZ) (sum) | J2 + drag | 360 | 2.827 | 6.294 | 2.719 | 6.147 | 92.8 | 41.1 | 41.1 | 40.6 | 1.5 | 0 | 1 |
| SCP, fixed slots, Sat-2 burns (sum) | CW | 360 | 0.112 | 0.894 | 0.009 | 0.057 | 3.9 | 0.0 | 0.0 | 0.0 | 200.4 | 0 | 0 |
| SCP, fixed slots, Sat-2 burns (sum) | Two-body | 360 | 0.173 | 1.025 | 0.062 | 0.279 | 5.3 | 0.0 | 0.0 | 0.0 | 200.4 | 0 | 0 |
| SCP, fixed slots, Sat-2 burns (sum) | Two-body + J2 | 360 | 2.922 | 6.761 | 2.781 | 6.806 | 93.1 | 24.7 | 23.3 | 0.0 | 195.1 | 5 | 89 |
| SCP, fixed slots, Sat-2 burns (sum) | J2 + drag | 360 | 2.973 | 6.888 | 2.782 | 6.821 | 92.8 | 24.7 | 23.3 | 0.0 | 195.0 | 5 | 89 |
| SCP, fixed slots, all burn (sum) | CW | 360 | 0.103 | 0.687 | 0.007 | 0.033 | 4.2 | 0.0 | 0.0 | 0.0 | 200.3 | 0 | 0 |
| SCP, fixed slots, all burn (sum) | Two-body | 360 | 0.166 | 0.842 | 0.061 | 0.275 | 4.2 | 0.0 | 0.0 | 0.0 | 200.4 | 0 | 0 |
| SCP, fixed slots, all burn (sum) | Two-body + J2 | 360 | 2.909 | 6.466 | 2.783 | 6.828 | 93.1 | 25.0 | 23.9 | 0.0 | 195.1 | 4 | 90 |
| SCP, fixed slots, all burn (sum) | J2 + drag | 360 | 2.960 | 6.560 | 2.784 | 6.843 | 92.8 | 24.7 | 23.6 | 0.0 | 195.0 | 4 | 89 |
| SCP + re-slotting (sum) | CW | 360 | 0.002 | 0.000 | 0.000 | 0.000 | 0.0 | 0.0 | 0.0 | 0.0 | 200.5 | 0 | 0 |
| SCP + re-slotting (sum) | Two-body | 360 | 0.067 | 0.264 | 0.057 | 0.265 | 0.0 | 0.0 | 0.0 | 0.0 | 200.5 | 0 | 0 |
| SCP + re-slotting (sum) | Two-body + J2 | 360 | 3.427 | 8.667 | 3.289 | 7.398 | 93.1 | 8.3 | 8.3 | 0.0 | 195.1 | 0 | 30 |
| SCP + re-slotting (sum) | J2 + drag | 360 | 3.472 | 8.823 | 3.289 | 7.390 | 92.8 | 8.3 | 8.3 | 0.0 | 195.0 | 0 | 30 |
| SCP, fixed slots, all burn (hybrid_0.5) | CW | 360 | 0.087 | 0.378 | 0.005 | 0.017 | 3.3 | 0.0 | 0.0 | 0.0 | 200.3 | 0 | 0 |
| SCP, fixed slots, all burn (hybrid_0.5) | Two-body | 360 | 0.150 | 0.484 | 0.060 | 0.275 | 3.9 | 0.0 | 0.0 | 0.0 | 200.4 | 0 | 0 |
| SCP, fixed slots, all burn (hybrid_0.5) | Two-body + J2 | 360 | 2.881 | 6.388 | 2.767 | 6.752 | 93.1 | 25.0 | 23.9 | 0.0 | 195.1 | 4 | 90 |
| SCP, fixed slots, all burn (hybrid_0.5) | J2 + drag | 360 | 2.933 | 6.481 | 2.768 | 6.766 | 92.8 | 25.0 | 23.6 | 0.0 | 195.0 | 5 | 90 |
| SCP, fixed slots, all burn (hybrid_1) | CW | 360 | 0.015 | 0.030 | 0.001 | 0.002 | 0.3 | 0.0 | 0.0 | 0.0 | 200.3 | 0 | 0 |
| SCP, fixed slots, all burn (hybrid_1) | Two-body | 360 | 0.080 | 0.353 | 0.056 | 0.265 | 0.3 | 0.0 | 0.0 | 0.0 | 200.3 | 0 | 0 |
| SCP, fixed slots, all burn (hybrid_1) | Two-body + J2 | 360 | 2.839 | 6.203 | 2.762 | 6.798 | 93.1 | 25.6 | 25.0 | 0.0 | 195.1 | 2 | 92 |
| SCP, fixed slots, all burn (hybrid_1) | J2 + drag | 360 | 2.890 | 6.372 | 2.763 | 6.804 | 92.8 | 25.6 | 24.7 | 0.0 | 195.0 | 3 | 92 |
| SCP, fixed slots, all burn (hybrid_2) | CW | 360 | 0.002 | 0.004 | 0.000 | 0.001 | 0.0 | 0.0 | 0.0 | 0.0 | 200.5 | 0 | 0 |
| SCP, fixed slots, all burn (hybrid_2) | Two-body | 360 | 0.067 | 0.269 | 0.056 | 0.265 | 0.0 | 0.0 | 0.0 | 0.0 | 200.3 | 0 | 0 |
| SCP, fixed slots, all burn (hybrid_2) | Two-body + J2 | 360 | 2.822 | 6.090 | 2.742 | 6.728 | 93.1 | 26.7 | 25.3 | 0.3 | 194.2 | 5 | 96 |
| SCP, fixed slots, all burn (hybrid_2) | J2 + drag | 360 | 2.873 | 6.293 | 2.743 | 6.741 | 92.8 | 26.7 | 25.6 | 0.6 | 194.1 | 4 | 96 |
| SCP, fixed slots, all burn (minmax) | CW | 360 | 0.936 | 3.536 | 0.246 | 0.916 | 33.6 | 0.0 | 0.0 | 0.0 | 200.5 | 0 | 0 |
| SCP, fixed slots, all burn (minmax) | Two-body | 360 | 0.968 | 3.513 | 0.275 | 0.921 | 33.6 | 0.0 | 0.0 | 0.0 | 200.5 | 0 | 0 |
| SCP, fixed slots, all burn (minmax) | Two-body + J2 | 360 | 2.924 | 6.108 | 2.715 | 6.132 | 93.1 | 7.2 | 6.9 | 0.0 | 195.3 | 1 | 26 |
| SCP, fixed slots, all burn (minmax) | J2 + drag | 360 | 2.970 | 6.295 | 2.717 | 6.146 | 92.8 | 7.2 | 6.9 | 0.0 | 195.2 | 1 | 26 |
| SCP + re-slotting (hybrid_0.5) | CW | 360 | 0.001 | 0.000 | 0.000 | 0.000 | 0.0 | 0.0 | 0.0 | 0.0 | 200.5 | 0 | 0 |
| SCP + re-slotting (hybrid_0.5) | Two-body | 360 | 0.064 | 0.217 | 0.057 | 0.249 | 0.0 | 0.0 | 0.0 | 0.0 | 200.5 | 0 | 0 |
| SCP + re-slotting (hybrid_0.5) | Two-body + J2 | 360 | 3.631 | 9.295 | 3.558 | 7.859 | 93.1 | 7.5 | 7.5 | 0.0 | 195.1 | 0 | 27 |
| SCP + re-slotting (hybrid_0.5) | J2 + drag | 360 | 3.671 | 9.532 | 3.558 | 7.859 | 92.8 | 7.5 | 7.5 | 0.0 | 195.0 | 0 | 27 |
| SCP + re-slotting (hybrid_1) | CW | 360 | 0.001 | 0.000 | 0.000 | 0.000 | 0.0 | 0.0 | 0.0 | 0.0 | 200.5 | 0 | 0 |
| SCP + re-slotting (hybrid_1) | Two-body | 360 | 0.065 | 0.217 | 0.059 | 0.249 | 0.0 | 0.0 | 0.0 | 0.0 | 200.5 | 0 | 0 |
| SCP + re-slotting (hybrid_1) | Two-body + J2 | 360 | 3.725 | 9.295 | 3.733 | 7.859 | 93.1 | 5.8 | 5.8 | 0.0 | 197.1 | 0 | 21 |
| SCP + re-slotting (hybrid_1) | J2 + drag | 360 | 3.768 | 9.532 | 3.734 | 7.859 | 92.8 | 5.8 | 5.8 | 0.0 | 197.0 | 0 | 21 |
| SCP + re-slotting (hybrid_2) | CW | 360 | 0.002 | 0.001 | 0.000 | 0.000 | 0.0 | 0.0 | 0.0 | 0.0 | 200.5 | 0 | 0 |
| SCP + re-slotting (hybrid_2) | Two-body | 360 | 0.066 | 0.217 | 0.060 | 0.249 | 0.0 | 0.0 | 0.0 | 0.0 | 200.5 | 0 | 0 |
| SCP + re-slotting (hybrid_2) | Two-body + J2 | 360 | 3.887 | 9.295 | 3.966 | 7.859 | 93.3 | 6.7 | 6.7 | 0.0 | 197.0 | 0 | 24 |
| SCP + re-slotting (hybrid_2) | J2 + drag | 360 | 3.933 | 9.532 | 3.966 | 7.859 | 93.1 | 6.7 | 6.7 | 0.0 | 197.0 | 0 | 24 |
| SCP + re-slotting (minmax) | CW | 360 | 0.181 | 1.378 | 0.050 | 0.387 | 7.8 | 0.0 | 0.0 | 0.0 | 200.4 | 0 | 0 |
| SCP + re-slotting (minmax) | Two-body | 360 | 0.243 | 1.377 | 0.108 | 0.394 | 7.8 | 0.0 | 0.0 | 0.0 | 200.4 | 0 | 0 |
| SCP + re-slotting (minmax) | Two-body + J2 | 360 | 4.210 | 9.320 | 4.415 | 7.859 | 94.7 | 6.1 | 5.8 | 0.0 | 197.2 | 1 | 22 |
| SCP + re-slotting (minmax) | J2 + drag | 360 | 4.260 | 9.558 | 4.416 | 7.859 | 94.4 | 6.1 | 5.8 | 0.0 | 197.2 | 1 | 22 |

## Figures

- `results/step3/fig_slot_error_scp_reslot.png`
- `results/step3/fig_slot_error_convex.png`
- `results/step3/fig_slot_error_cw.png`
- `results/step3/fig_cw_breakdown.png`
