# Why the sweep is in-plane only: cross-track motion in CW

**Claim.** Under the Clohessy–Wiltshire (CW) model, cross-track motion is
decoupled from in-plane motion. It is a pure harmonic oscillation at the
orbital rate *n*, with no secular drift. Three consequences:

1. An out-of-plane disturbance never makes a satellite drift through the
   formation the way an along-track or radial one does.
2. The cross-track component can only *increase* the distance to a neighbour
   that stays in the plane, so an in-plane-only sweep is the conservative case
   for keep-out safety.
3. The fuel needed to cancel it is exactly |Δv_z|. It adds at most that much to
   the in-plane recovery cost, and the in-plane cost is unchanged.

## 1. Equations of motion

Use the Hill/LVLH frame of a circular chief orbit with mean motion
$n = \sqrt{\mu/a^3}$: *x* is radial, *y* along-track and *z* cross-track
(orbit normal). With control acceleration $\mathbf{u} = (u_x, u_y, u_z)$,
the CW equations are

$$
\begin{aligned}
\ddot x - 2n\dot y - 3n^2 x &= u_x \\
\ddot y + 2n\dot x &= u_y \\
\ddot z + n^2 z &= u_z
\end{aligned}
$$

The third equation contains no *x* or *y* terms, and the first two contain no
*z* terms. The state therefore splits into $(x, y, \dot x, \dot y)$ and
$(z, \dot z)$, and the state transition matrix is block diagonal (see
`cwsim/dynamics.py::cw_stm`, rows/columns 2 and 5):

$$
\Phi(t) = \begin{bmatrix} \Phi_{\text{in}}(t) & 0 \\ 0 & \Phi_{\text{out}}(t)\end{bmatrix},
\qquad
\Phi_{\text{out}}(t) = \begin{bmatrix} \cos nt & \tfrac{1}{n}\sin nt \\ -n\sin nt & \cos nt \end{bmatrix}.
$$

An impulse is $\Delta\mathbf{x} = B\,\Delta\mathbf{v}$ with $B = [0;\ I_3]$, so a
cross-track impulse only changes $\dot z$. The input matrix is block diagonal
too, and the coupling stays absent with impulsive control.

## 2. Cross-track motion is bounded and has no drift

With $u_z = 0$, the solution is

$$
z(t) = z_0\cos nt + \frac{\dot z_0}{n}\sin nt = A\cos(nt - \varphi),
\qquad A = \sqrt{z_0^2 + (\dot z_0/n)^2}.
$$

This is bounded for all time: $|z(t)| \le A$, and it is periodic with the
orbital period. There is no $t$-linear term. Compare the in-plane solution, whose
along-track position contains the secular term

$$
y(t) \supset -\,3\,(2 n x_0 + \dot y_0)\,t ,
$$

which is the drift that carries the hit satellite through its neighbours'
slots in this study.

**Size for the sweep.** At 550 km, $n = 1.095\times10^{-3}$ rad/s. A purely
cross-track kick $\Delta v_z$ applied at $z_0 = 0$ gives
$A = \Delta v_z / n$: 46 m for 0.05 m/s and 183 m for 0.2 m/s. The satellite
crosses the formation plane ($z = 0$) twice per orbit and never moves along-track.

## 3. The out-of-plane component cannot cause a keep-out violation

The two neighbours are not hit, so they stay in the plane ($z_j \equiv 0$)
until they burn. For the hit satellite *i*,

$$
\|\mathbf r_i - \mathbf r_j\|^2 = (x_i - x_j)^2 + (y_i - y_j)^2 + z_i^2
\;\ge\; (x_i - x_j)^2 + (y_i - y_j)^2 .
$$

Because of decoupling, the in-plane terms are the same as for a disturbance
with $\Delta v_z = 0$. So for any disturbance, the separation is at least the
separation under its in-plane projection. In this sense the in-plane sweep is
the worst case for the keep-out: it covers the separation-reducing part of every 3D
disturbance whose in-plane part lies on the swept grid.

(If the recovery deliberately moves the neighbours out of plane, the
inequality no longer holds term by term. The planner is free to do that, but it
never has to.)

## 4. Fuel to cancel the cross-track motion: exactly n·A

Define the cross-track "energy" amplitude $E = \sqrt{n^2 z^2 + \dot z^2} = nA$.
It is constant while coasting. An impulse $\Delta v_z$ changes $\dot z$ by
$\Delta v_z$ and leaves $z$ unchanged, so by the triangle inequality
$|\Delta E| \le |\Delta v_z|$. Returning to the slot needs $E = 0$, so

$$
\sum_k |\Delta v_{z,k}| \;\ge\; nA .
$$

A single burn $\Delta v_z = -\dot z$ at a plane crossing ($z = 0$, which happens
every half orbit, well inside the 2.15-orbit horizon) meets this bound exactly.
For a kick at $z_0 = 0$, the minimum cost is $nA = |\Delta v_z|$: you pay back
exactly the out-of-plane disturbance.

With the planner's per-burn L2 norm cost, the in-plane and cross-track costs are
not simply added, because both can share a burn. They still satisfy

$$
\max(J_{\text{in}},\, J_{\text{out}}) \;\le\; J_{3D} \;\le\; J_{\text{in}} + J_{\text{out}},
\qquad J_{\text{out}} = |\Delta v_z| ,
$$

so the 3D cost is known to within $|\Delta v_z|$ from the in-plane sweep alone.
(The upper bound comes from flying the in-plane optimum and adding one plane-crossing burn.)

## 5. Where this stops being true

The derivation relies on the CW assumptions. Each of these couples the planes:

| Effect | Coupling | Relevance here |
|---|---|---|
| Nonlinear gravity (second order in ρ/a) | Terms like $z^2/a$ enter the radial equation | ρ/a ≈ 1.4×10⁻⁴ at 1 km, so the error is about 10⁻⁴ of the in-plane motion |
| Eccentric chief | The time-varying frame rate couples *x* and *z* only at O(e·ρ) | The chief is circular by construction |
| **J2** | A differential inclination δi drives differential nodal precession, so the cross-track amplitude and phase drift secularly (Schweighart–Sedwick) | Rate ≈ $-\tfrac{3}{2}nJ_2(R_E/a)^2\sin i\,\delta i$ per unit time. Small over 3 orbits; checked numerically in Step 3 |
| Drag | Differential ballistic coefficient gives along-track drift | Identical satellites: second order only |

Step 3 re-propagates every plan with two-body + J2 (optional drag) to check the
in-plane conclusions numerically.

## 6. Note on the repository

A teammate's sweep (`my_trade_studies/magnitude_delay_angular_sweep*.py`)
added an out-of-plane disturbance angle (`phi_deg`). Its results are not
in the repository, so this note does not rely on them.
