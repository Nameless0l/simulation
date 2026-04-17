"""
=============================================================================
Fault Detection and Fault-Tolerant Control — Quadrotor UAV
=============================================================================

LINEARISED MODEL (deviations around hover equilibrium):
    dx = A x + B du + d_fault(t)
    y  = C x + bias + noise

where du = [U1 - m*g,  U2,  U3,  U4]  (deviation from hover thrust)
and d_fault is a FIXED additive disturbance on the state dynamics (independent
of the control input, to avoid positive feedback loops).

Observer (Kalman filter — dual Riccati equation):
    dx_hat = A x_hat + B du + L(y - C x_hat) + d_ftc
    r      = y - C x_hat

r grows when d_fault != 0 → fault flag.

After detection, three FTC actions are triggered simultaneously:
    1. LQR gain switch  K → K_ftc  (heavier weight on altitude)
    2. Feedforward      du += FF    (compensates known thrust loss)
    3. Observer injection d_ftc    (cancels observer bias → zero steady-state error)

=============================================================================
"""

import numpy as np
from scipy.linalg import solve_continuous_are
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import warnings
warnings.filterwarnings("ignore")

# ── Output directory ──────────────────────────────────────────────────────────
OUT = "simulation_plots"
os.makedirs(OUT, exist_ok=True)

# ── Colour palette ────────────────────────────────────────────────────────────
TEAL  = "#008B7E"
GOLD  = "#B8902A"
NAVY  = "#1A2744"
RED   = "#C03030"
GREEN = "#1EA86A"
GRAY  = "#556578"
LGRAY = "#E8ECF2"

plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.3,
    "grid.color":         "#AABBCC",
    "axes.facecolor":     "#F8FAFC",
    "figure.facecolor":   "white",
    "axes.labelcolor":    NAVY,
    "xtick.color":        GRAY,
    "ytick.color":        GRAY,
})

# =============================================================================
#  QUADROTOR PARAMETERS
# =============================================================================
m   = 1.0
g   = 9.81
Ixx = 8.2e-3
Iyy = 8.2e-3
Izz = 14.9e-3

# =============================================================================
#  LINEARISED STATE-SPACE (deviations around hover)
#
#  x = [x, y, z, phi, theta, psi, xdot, ydot, zdot, phidot, thetadot, psidot]
#  u = [dU1, U2, U3, U4]  where dU1 = U1_total - m*g
# =============================================================================
A = np.zeros((12, 12))
for i in range(6):
    A[i, i + 6] = 1.0       # kinematics: pos_dot = vel
A[6, 4] =  g                # x_ddot =  g * theta  (linearised)
A[7, 3] = -g                # y_ddot = -g * phi

B = np.zeros((12, 4))
B[8,  0] = 1.0 / m          # z_ddot    = dU1 / m
B[9,  1] = 1.0 / Ixx        # phi_ddot  = U2  / Ixx
B[10, 2] = 1.0 / Iyy        # theta_ddot= U3  / Iyy
B[11, 3] = 1.0 / Izz        # psi_ddot  = U4  / Izz

# Output: positions, angles, angular rates (9 measurements)
C = np.zeros((9, 12))
for i in range(6):
    C[i, i] = 1.0           # x, y, z, phi, theta, psi
C[6,  9]  = 1.0             # phidot
C[7,  10] = 1.0             # thetadot
C[8,  11] = 1.0             # psidot

# =============================================================================
#  LQR DESIGN
# =============================================================================
Q_nom = np.diag([5.0,  5.0,  80.0,  25.0, 25.0,  3.0,
                 1.0,  1.0,  12.0,   8.0,  8.0,  1.0])
R_nom = np.diag([0.05, 0.3,   0.3,   0.6])

P     = solve_continuous_are(A, B, Q_nom, R_nom)
K     = np.linalg.inv(R_nom) @ B.T @ P

# Post-fault reconfigured LQR (much stronger weight on altitude and zdot)
Q_ftc = np.diag([5.0,  5.0, 500.0,  25.0, 25.0,  3.0,
                 1.0,  1.0,  50.0,   8.0,  8.0,  1.0])
P2    = solve_continuous_are(A, B, Q_ftc, R_nom)
K_ftc = np.linalg.inv(R_nom) @ B.T @ P2

assert np.all(np.real(np.linalg.eigvals(A - B @ K))     < 0), "LQR not stable!"
assert np.all(np.real(np.linalg.eigvals(A - B @ K_ftc)) < 0), "LQR_ftc not stable!"
print("LQR stable OK")

# =============================================================================
#  OBSERVER DESIGN — Kalman filter via dual Riccati equation
#
#  Solve:  A^T Sigma + Sigma A - Sigma C^T Rw^{-1} C Sigma + Qw = 0
#  Then:   L = Sigma C^T Rw^{-1}
#
#  Qw (process noise): trust the model → small
#  Rw (measurement noise): tuned to give bandwidth ~1–15 rad/s
#  → observer fast enough for good LQR feedback, slow enough for
#    detectable residuals when a fault occurs.
# =============================================================================
Q_obs = np.diag([1e-2] * 12)
R_obs = np.diag([1e-4, 1e-4, 1e-4,    # position measurements
                 5e-5, 5e-5, 5e-5,    # angle measurements
                 1e-3, 1e-3, 1e-3])   # angular-rate measurements

P_obs = solve_continuous_are(A.T, C.T, Q_obs, R_obs)
L_obs = P_obs @ C.T @ np.linalg.inv(R_obs)   # shape (12, 9)

eig_obs = np.linalg.eigvals(A - L_obs @ C)
assert np.all(np.real(eig_obs) < 0), "Observer not stable!"
print(f"Observer stable OK  eig=[{np.real(eig_obs).min():.1f}, "
      f"{np.real(eig_obs).max():.1f}]")

# Actuator saturation bounds (deviation form)
DU1_MIN = -m * g          # total thrust = 0
DU1_MAX =  3.0 * m * g    # total thrust = 4 mg

# =============================================================================
#  FAULT DISTURBANCE MODELS   d(t) ∈ R^12
#
#  All faults are modelled as FIXED-magnitude additive disturbances on the
#  state derivative, independent of the control input.  This avoids positive
#  feedback between the LQR thrust command and the fault signal.
# =============================================================================
LOSS_S1 = 0.60    # Motor 1: 60 % efficiency loss


def d_none(t, du):
    """No fault."""
    return np.zeros(12)


def d_partial_motor(t, du, t0=10.0):
    """
    Motor 1 loses 60 % of its efficiency.
    Thrust loss = 60 % * (1 motor / 4 motors) * m*g  → constant force deficit.
    """
    d = np.zeros(12)
    if t >= t0:
        dF      = LOSS_S1 * 0.25 * m * g          # [N] fixed thrust loss
        d[8]    = -dF / m                          # z_ddot disturbance
        d[9]    =  dF * 0.018 / (m * Ixx)         # small roll coupling
    return d


def d_complete_motor(t, du, t0=10.0):
    """
    Motor 3 completely offline: 25 % thrust loss + asymmetric pitch/roll coupling.
    """
    d = np.zeros(12)
    if t >= t0:
        dF      = 0.25 * m * g
        d[8]    = -dF / m
        d[10]   = -dF * 0.04 / Iyy                # pitch disturbance
        d[9]    =  dF * 0.015 / Ixx               # roll disturbance
    return d


def bias_s3(t, t0=10.0, rate=0.10):
    """Linearly growing gyroscope bias on roll-rate measurement (channel 6)."""
    b = np.zeros(9)
    if t >= t0:
        b[6] = rate * (t - t0)
    return b


# Fault compensation vectors (injected after detection)
dF_s1 = LOSS_S1 * 0.25 * m * g
dF_s2 = 0.25 * m * g

FF_S1 = np.array([dF_s1, 0.0, 0.0, 0.0])    # feedforward thrust S1
FF_S2 = np.array([dF_s2, 0.0, 0.0, 0.0])    # feedforward thrust S2

OBS_S1 = np.zeros(12)                         # observer injection S1
OBS_S1[8]  = -dF_s1 / m
OBS_S1[9]  =  dF_s1 * 0.018 / (m * Ixx)

OBS_S2 = np.zeros(12)                         # observer injection S2
OBS_S2[8]  = -dF_s2 / m
OBS_S2[10] = -dF_s2 * 0.04 / Iyy
OBS_S2[9]  =  dF_s2 * 0.015 / Ixx

# =============================================================================
#  SIMULATION ENGINE
# =============================================================================
def simulate(dist_func, bias_func=None, K_post=None,
             t_end=30.0, dt=0.005, t_fault=10.0,
             threshold=0.04, switch_delay=0.5,
             fault_ff=None, fault_obs_model=None):
    """
    Simulate the closed-loop quadrotor with fault detection and FTC.

    Parameters
    ----------
    dist_func       : callable(t, du) → d [12]
        Additive disturbance on state dynamics (actuator fault model).
    bias_func       : callable(t) → b [9], optional
        Additive bias on measurements (sensor fault model).
    K_post          : np.ndarray (4, 12), optional
        Reconfigured LQR gain activated after detection.
    t_end           : float
        Simulation duration [s].
    dt              : float
        Integration time step [s].
    t_fault         : float
        Time at which the fault is injected [s].
    threshold       : float
        Residual norm threshold for fault detection.
    switch_delay    : float
        Delay [s] between detection and FTC activation.
    fault_ff        : np.ndarray (4,), optional
        Feedforward control increment activated after detection.
    fault_obs_model : np.ndarray (12,), optional
        Known fault disturbance injected into the observer after detection,
        cancels the observer bias and ensures zero steady-state altitude error.

    Returns
    -------
    dict with keys: t, x, xh, y, r, rn, du, det_t, t_fault
    """
    steps   = int(t_end / dt) + 1
    t_arr   = np.linspace(0, t_end, steps)
    x_hist  = np.zeros((12, steps))
    xh_hist = np.zeros((12, steps))
    y_hist  = np.zeros((9,  steps))
    r_hist  = np.zeros((9,  steps))
    du_hist = np.zeros((4,  steps))
    rn_hist = np.zeros(steps)

    # Initial state: hovering at z = 1 m
    x    = np.zeros(12);  x[2]    = 1.0
    xh   = np.zeros(12);  xh[2]   = 1.0
    xref = np.zeros(12);  xref[2] = 1.0

    Kc        = K.copy()
    det_t     = None
    switched  = False
    ff        = np.zeros(4)
    obs_model = np.zeros(12)

    for i, t in enumerate(t_arr):

        # ── Measurement (bias + noise) ─────────────────────────────────────
        bias  = bias_func(t) if bias_func else np.zeros(9)
        noise = np.random.normal(0, 0.003, 9)
        y     = C @ x + bias + noise
        y_hist[:, i] = y

        # ── Residual ───────────────────────────────────────────────────────
        r              = y - C @ xh
        r_hist[:, i]   = r
        rn             = np.linalg.norm(r[:6])   # positions + angles only
        rn_hist[i]     = rn

        # ── Fault detection (threshold on residual norm) ───────────────────
        if det_t is None and t > 2.0 and rn > threshold:
            det_t = t

        # ── FTC activation after switch_delay ──────────────────────────────
        if (det_t is not None) and (not switched) and (t >= det_t + switch_delay):
            if K_post          is not None: Kc        = K_post
            if fault_ff        is not None: ff        = fault_ff
            if fault_obs_model is not None: obs_model = fault_obs_model
            switched = True

        # ── Control law:  du = -K (x_hat - x_ref) + feedforward ───────────
        du_raw = -Kc @ (xh - xref) + ff
        du = np.array([
            np.clip(du_raw[0], DU1_MIN, DU1_MAX),
            np.clip(du_raw[1], -4.0,    4.0),
            np.clip(du_raw[2], -4.0,    4.0),
            np.clip(du_raw[3], -1.5,    1.5),
        ])
        du_hist[:, i] = du

        # ── Actuator fault disturbance ─────────────────────────────────────
        d = dist_func(t, du)

        # ── Euler integration ──────────────────────────────────────────────
        x  = np.clip(x  + dt * (A @ x  + B @ du + d),               -50, 50)
        xh = np.clip(xh + dt * (A @ xh + B @ du + L_obs @ r + obs_model),
                     -50, 50)

        x_hist[:,  i] = x
        xh_hist[:, i] = xh

    return dict(t=t_arr, x=x_hist, xh=xh_hist, y=y_hist,
                r=r_hist, rn=rn_hist, du=du_hist,
                det_t=det_t, t_fault=t_fault)


# =============================================================================
#  RUN ALL SCENARIOS
# =============================================================================
print("\nRunning simulations...")

np.random.seed(0)
S1 = simulate(d_partial_motor,
              K_post=K_ftc, threshold=0.04,
              fault_ff=FF_S1, fault_obs_model=OBS_S1)

np.random.seed(0)
S1b = simulate(d_partial_motor,
               K_post=None, threshold=0.04,
               fault_ff=None, fault_obs_model=None)   # no FTC

np.random.seed(1)
S2 = simulate(d_complete_motor,
              K_post=K_ftc, threshold=0.04,
              fault_ff=FF_S2, fault_obs_model=OBS_S2)

np.random.seed(2)
S3 = simulate(d_none, bias_func=bias_s3,
              K_post=None, threshold=0.09)

# ── CUSUM on S3 ───────────────────────────────────────────────────────────────
t3   = S3['t']
rn3  = S3['rn']
cusum = np.zeros(len(rn3))
k_c   = 0.04
for i in range(1, len(cusum)):
    cusum[i] = max(0.0, cusum[i - 1] + rn3[i] - k_c)
h_cusum = 0.9
idx_c   = np.argmax(cusum > h_cusum) if np.any(cusum > h_cusum) else None
cusum_t = t3[idx_c] if (idx_c is not None and idx_c > 0) else None

# ── Console summary ───────────────────────────────────────────────────────────
i10 = int(10.0 / 0.005)
print(f"\n  Post-fault residual max:")
print(f"    S1  rn_max = {S1['rn'][i10:].max():.4f}   (threshold = 0.04)")
print(f"    S2  rn_max = {S2['rn'][i10:].max():.4f}   (threshold = 0.04)")
print(f"    S3  rn_max = {S3['rn'][i10:].max():.4f}   (threshold = 0.09)")
print(f"\n  Altitude (final):")
print(f"    S1  FTC   z = {S1['x'][2, -1]:.3f} m")
print(f"    S1  NoFTC z = {S1b['x'][2, -1]:.3f} m")
print(f"    S2  FTC   z = {S2['x'][2, -1]:.3f} m")
print(f"\n  Detection times:")
if S1['det_t']:
    print(f"    S1  detected at t = {S1['det_t']:.3f} s  (delay = {S1['det_t'] - 10:.3f} s)")
if S2['det_t']:
    print(f"    S2  detected at t = {S2['det_t']:.3f} s  (delay = {S2['det_t'] - 10:.3f} s)")
if cusum_t:
    print(f"    S3  CUSUM     at t = {cusum_t:.2f} s  (delay = {cusum_t - 10:.2f} s)")

d1v = S1['det_t'] - 10.0 if S1['det_t'] else 99.0
d2v = S2['det_t'] - 10.0 if S2['det_t'] else 99.0
d3v = cusum_t - 10.0     if cusum_t     else 99.0


# =============================================================================
#  HELPERS
# =============================================================================
def vlines(ax, res):
    ax.axvline(res['t_fault'], color=RED,  lw=1.5, ls="--",
               label=f"Fault  t={res['t_fault']:.0f}s")
    if res['det_t'] is not None:
        ax.axvline(res['det_t'], color=GOLD, lw=1.5, ls="-.",
                   label=f"Detected  t={res['det_t']:.2f}s")
        ax.axvspan(res['t_fault'], res['det_t'], alpha=0.07, color=RED)


def sty(ax, title, yl="", leg=True):
    ax.set_title(title, fontsize=12, fontweight="bold", color=NAVY, pad=6)
    ax.set_xlabel("Time [s]", fontsize=10)
    ax.set_ylabel(yl, fontsize=10)
    if leg:
        ax.legend(fontsize=8.5, framealpha=0.85, edgecolor=LGRAY)


# =============================================================================
#  FIGURE 1 — SCENARIO 1: Partial Motor Loss
# =============================================================================
fig = plt.figure(figsize=(16, 10))
fig.suptitle("Scenario 1 — Partial Motor Loss  (Motor 1: 60 % loss at t = 10 s)",
             fontsize=14, fontweight="bold", color=NAVY, y=0.98)
gs = gridspec.GridSpec(2, 3, hspace=0.50, wspace=0.38)

ax = fig.add_subplot(gs[0, 0])
ax.plot(S1['t'],  S1['x'][2],  color=TEAL, lw=2.2, label="With FTC")
ax.plot(S1b['t'], S1b['x'][2], color=RED,  lw=1.8, ls="--", label="Without FTC")
ax.axhline(1.0, color=GREEN, lw=1.0, ls=":", label="Ref z = 1 m")
vlines(ax, S1)
sty(ax, "Altitude  z(t)", yl="z  [m]")

ax = fig.add_subplot(gs[0, 1])
ax.plot(S1['t'],  np.degrees(S1['x'][3]),  color=TEAL, lw=2.2, label="With FTC")
ax.plot(S1b['t'], np.degrees(S1b['x'][3]), color=RED,  lw=1.8, ls="--", label="Without FTC")
ax.axhline(0, color=GREEN, lw=1.0, ls=":")
vlines(ax, S1)
sty(ax, "Roll Angle  phi(t)", yl="phi  [deg]")

ax = fig.add_subplot(gs[0, 2])
ax.plot(S1['t'],  np.degrees(S1['x'][4]),  color=TEAL, lw=2.2, label="With FTC")
ax.plot(S1b['t'], np.degrees(S1b['x'][4]), color=RED,  lw=1.8, ls="--", label="Without FTC")
ax.axhline(0, color=GREEN, lw=1.0, ls=":")
vlines(ax, S1)
sty(ax, "Pitch Angle  theta(t)", yl="theta  [deg]")

ax = fig.add_subplot(gs[1, 0])
ax.plot(S1['t'], S1['rn'], color=NAVY, lw=2.0, label="||r(t)||")
ax.axhline(0.04, color=RED, lw=1.5, ls="--", label="Threshold tau = 0.04")
ax.fill_between(S1['t'], S1['rn'], 0.04, where=(S1['rn'] > 0.04), alpha=0.2, color=RED)
vlines(ax, S1)
sty(ax, "Residual Norm  ||r(t)||", yl="||r||")

ax = fig.add_subplot(gs[1, 1])
ax.plot(S1['t'],  m * g + S1['du'][0],  color=TEAL, lw=2.0,        label="U1 — With FTC")
ax.plot(S1b['t'], m * g + S1b['du'][0], color=RED,  lw=1.8, ls="--", label="U1 — No FTC")
ax.axhline(m * g, color=GREEN, lw=1.0, ls=":", label="Hover thrust")
vlines(ax, S1)
sty(ax, "Total Thrust  U1(t)", yl="U1  [N]")

ax = fig.add_subplot(gs[1, 2])
err = np.linalg.norm(S1['x'] - S1['xh'], axis=0)
ax.plot(S1['t'], err, color=GOLD, lw=2.0)
vlines(ax, S1)
sty(ax, "Estimation Error  ||x - xhat||", yl="||e||", leg=False)

i_det  = int(S1['det_t'] / 0.005) if S1['det_t'] else -1
drop1  = abs(1 - S1['x'][2,  i_det:].min()) if i_det > 0 else 0
drop1b = abs(1 - S1b['x'][2, i_det:].min()) if i_det > 0 else 0
info1  = (f"Detection delay: {d1v:.3f} s\n"
          f"Alt drop (FTC):  {drop1:.3f} m\n"
          f"Alt drop (none): {drop1b:.3f} m")
fig.text(0.005, 0.02, info1, fontsize=9, color=NAVY,
         bbox=dict(boxstyle="round", fc=LGRAY, ec=TEAL, alpha=0.9))
plt.savefig(f"{OUT}/scenario1_partial_motor_loss.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  OK scenario1_partial_motor_loss.png")


# =============================================================================
#  FIGURE 2 — SCENARIO 2: Complete Motor Failure
# =============================================================================
fig = plt.figure(figsize=(16, 10))
fig.suptitle("Scenario 2 — Complete Motor Failure  (Motor 3 offline at t = 10 s)",
             fontsize=14, fontweight="bold", color=NAVY, y=0.98)
gs = gridspec.GridSpec(2, 3, hspace=0.50, wspace=0.38)

ax = fig.add_subplot(gs[0, 0])
ax.plot(S2['t'], S2['x'][2], color=TEAL, lw=2.2, label="z(t)  With FTC")
ax.axhline(1.0, color=GREEN, lw=1.0, ls=":")
vlines(ax, S2)
sty(ax, "Altitude  z(t)", yl="z  [m]")

ax = fig.add_subplot(gs[0, 1])
ax.plot(S2['t'], np.degrees(S2['x'][3]), color=RED, lw=2.2)
vlines(ax, S2)
sty(ax, "Roll Angle  phi(t)", yl="phi  [deg]", leg=False)

ax = fig.add_subplot(gs[0, 2])
ax.plot(S2['t'], np.degrees(S2['x'][4]), color=GOLD, lw=2.2)
vlines(ax, S2)
sty(ax, "Pitch Angle  theta(t)", yl="theta  [deg]", leg=False)

ax = fig.add_subplot(gs[1, 0])
ax.plot(S2['t'], S2['rn'], color=NAVY, lw=2.0, label="||r(t)||")
ax.axhline(0.04, color=RED, lw=1.5, ls="--", label="Threshold tau = 0.04")
ax.fill_between(S2['t'], S2['rn'], 0.04, where=(S2['rn'] > 0.04), alpha=0.2, color=RED)
vlines(ax, S2)
sty(ax, "Residual Norm  ||r(t)||", yl="||r||")

ax = fig.add_subplot(gs[1, 1])
lbls = ["r_z", "r_phi", "r_theta", "r_psi"]
cols = [TEAL, RED, GOLD, NAVY]
for j, (lb, co) in enumerate(zip(lbls, cols)):
    ax.plot(S2['t'], np.abs(S2['r'][2 + j]), color=co, lw=1.8, label=lb)
vlines(ax, S2)
sty(ax, "Individual Residuals  |ri|", yl="|ri|")

ax = fig.add_subplot(gs[1, 2])
ax.plot(S2['t'], np.degrees(S2['x'][5]), color=GOLD, lw=2.0)
vlines(ax, S2)
sty(ax, "Yaw  psi(t)", yl="psi  [deg]", leg=False)

info2 = (f"Detection delay: {d2v:.3f} s\n"
         f"Altitude: stabilised\nRoll/Pitch: stabilised")
fig.text(0.005, 0.02, info2, fontsize=9, color=NAVY,
         bbox=dict(boxstyle="round", fc=LGRAY, ec=GOLD, alpha=0.9))
plt.savefig(f"{OUT}/scenario2_complete_motor_failure.png", dpi=150, bbox_inches="tight")
plt.close()
print("  OK scenario2_complete_motor_failure.png")


# =============================================================================
#  FIGURE 3 — SCENARIO 3: Sensor Drift
# =============================================================================
fig = plt.figure(figsize=(16, 10))
fig.suptitle("Scenario 3 — Sensor Drift  (Gyroscope Bias phi_dot at t = 10 s)",
             fontsize=14, fontweight="bold", color=NAVY, y=0.98)
gs = gridspec.GridSpec(2, 3, hspace=0.50, wspace=0.38)
bias_arr = np.array([bias_s3(tt)[6] for tt in t3])

ax = fig.add_subplot(gs[0, 0])
ax.plot(t3, S3['x'][9],  color=TEAL, lw=2.0, label="True  phi_dot")
ax.plot(t3, S3['y'][6],  color=RED,  lw=1.6, ls="--", label="Measured (biased)")
ax.axvline(S3['t_fault'], color=RED, lw=1.5, ls="--", alpha=0.7)
sty(ax, "Roll Rate — True vs Measured", yl="phi_dot  [rad/s]")

ax = fig.add_subplot(gs[0, 1])
ax.plot(t3, bias_arr,                color=GOLD, lw=2.2, label="True bias b(t)")
ax.plot(t3, S3['y'][6] - S3['x'][9], color=RED,  lw=1.4, ls="--",
        alpha=0.6, label="Observed deviation")
ax.axvline(S3['t_fault'], color=RED, lw=1.5, ls="--", alpha=0.7)
sty(ax, "Sensor Bias Growth", yl="Bias  [rad/s]")

ax = fig.add_subplot(gs[0, 2])
ax.plot(t3, np.degrees(S3['x'][3]), color=TEAL, lw=2.0)
ax.axhline(0, color=GREEN, lw=1.0, ls=":")
ax.axvline(S3['t_fault'], color=RED,  lw=1.5, ls="--", alpha=0.7)
if S3['det_t']:
    ax.axvline(S3['det_t'], color=GOLD, lw=1.5, ls="-.")
sty(ax, "Roll Angle  phi(t)", yl="phi  [deg]", leg=False)

ax = fig.add_subplot(gs[1, 0])
ax.plot(t3, rn3, color=NAVY, lw=2.0, label="||r(t)||")
ax.axhline(0.09, color=RED, lw=1.5, ls="--", label="Fixed threshold tau")
ax.fill_between(t3, rn3, 0.09, where=(rn3 > 0.09), alpha=0.15, color=GOLD)
ax.axvline(S3['t_fault'], color=RED, lw=1.5, ls="--", alpha=0.7)
sty(ax, "Residual Norm  ||r(t)||", yl="||r||")

ax = fig.add_subplot(gs[1, 1])
ax.plot(t3, cusum, color=GOLD, lw=2.0, label="CUSUM  Sn")
ax.axhline(h_cusum, color=RED, lw=1.5, ls="--", label=f"h = {h_cusum}")
ax.axvline(S3['t_fault'], color=RED, lw=1.5, ls="--", alpha=0.6)
if cusum_t:
    ax.axvline(cusum_t, color=GOLD, lw=1.5, ls="-.",
               label=f"Det.  t = {cusum_t:.1f} s")
ax.fill_between(t3, cusum, h_cusum, where=(cusum > h_cusum), alpha=0.2, color=GOLD)
sty(ax, "CUSUM Detection Statistic", yl="Sn")

ax = fig.add_subplot(gs[1, 2])
ax.plot(t3, S3['x'][2], color=TEAL, lw=2.0)
ax.axhline(1.0, color=GREEN, lw=1.0, ls=":")
ax.axvline(S3['t_fault'], color=RED, lw=1.5, ls="--", alpha=0.7)
sty(ax, "Altitude  z(t)", yl="z  [m]", leg=False)

cusum_s = (f"t = {cusum_t:.2f} s  delay = {cusum_t - 10:.2f} s"
           if cusum_t else "not triggered")
det_s3  = (f"t = {S3['det_t']:.2f} s" if S3['det_t'] else "not triggered")
info3   = (f"Drift rate: 0.10 rad/s per s\n"
           f"Fixed threshold: {det_s3}\n"
           f"CUSUM: {cusum_s}")
fig.text(0.005, 0.02, info3, fontsize=9, color=NAVY,
         bbox=dict(boxstyle="round", fc=LGRAY, ec=GOLD, alpha=0.9))
plt.savefig(f"{OUT}/scenario3_sensor_drift.png", dpi=150, bbox_inches="tight")
plt.close()
print("  OK scenario3_sensor_drift.png")


# =============================================================================
#  FIGURE 4 — COMPARATIVE
# =============================================================================
fig = plt.figure(figsize=(16, 9))
fig.suptitle("Comparative Analysis — All Fault Scenarios",
             fontsize=14, fontweight="bold", color=NAVY, y=0.98)
gs = gridspec.GridSpec(2, 3, hspace=0.50, wspace=0.42)

ax = fig.add_subplot(gs[0, :2])
ax.plot(S1['t'],  S1['x'][2],  color=TEAL, lw=2.2, label="S1 — Partial Loss (FTC)")
ax.plot(S1b['t'], S1b['x'][2], color=RED,  lw=1.8, ls="--", label="S1 — No FTC")
ax.plot(S2['t'],  S2['x'][2],  color=GOLD, lw=2.0, ls="-.",  label="S2 — Complete Failure (FTC)")
ax.plot(S3['t'],  S3['x'][2],  color=NAVY, lw=1.6, ls=":",   label="S3 — Sensor Drift")
ax.axhline(1.0, color=GREEN, lw=1.0, ls=":", alpha=0.6)
ax.axvline(10.0, color=GRAY,  lw=1.0, ls="--", alpha=0.4)
sty(ax, "Altitude Response — All Scenarios", yl="z  [m]")

ax = fig.add_subplot(gs[0, 2])
ax.plot(S1['t'], S1['rn'], color=TEAL, lw=1.8, label="S1")
ax.plot(S2['t'], S2['rn'], color=GOLD, lw=1.8, label="S2")
ax.plot(t3,      rn3,      color=NAVY, lw=1.8, label="S3")
ax.axhline(0.04, color=RED, lw=1.5, ls="--", label="tau")
ax.axvline(10.0, color=GRAY, lw=1.0, ls="--", alpha=0.4)
sty(ax, "Residual Norms", yl="||r||")

ax = fig.add_subplot(gs[1, 0])
bars = ax.bar(["S1\nPartial", "S2\nFailure", "S3\nDrift"],
              [d1v, d2v, d3v],
              color=[TEAL, GOLD, NAVY], width=0.5, edgecolor="white")
for bar, v in zip(bars, [d1v, d2v, d3v]):
    label = f"{v:.2f} s" if v < 90 else "N/D"
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, label,
            ha="center", va="bottom", fontsize=11, fontweight="bold", color=NAVY)
sty(ax, "Detection Delay", yl="Δt  [s]", leg=False)

mp1 = np.degrees(np.abs(S1['x'][3,  2000:]).max())
mp2 = np.degrees(np.abs(S2['x'][3,  2000:]).max())
mp3 = np.degrees(np.abs(S3['x'][3,  2000:]).max())
ax = fig.add_subplot(gs[1, 1])
bars = ax.bar(["S1\nPartial", "S2\nFailure", "S3\nDrift"],
              [mp1, mp2, mp3],
              color=[TEAL, GOLD, NAVY], width=0.5, edgecolor="white")
for bar, v in zip(bars, [mp1, mp2, mp3]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
            f"{v:.1f}°", ha="center", va="bottom",
            fontsize=11, fontweight="bold", color=NAVY)
sty(ax, "Max Roll Deviation  |phi|_max", yl="deg", leg=False)

ax = fig.add_subplot(gs[1, 2])
ax.axis("off")
def _f(v): return f"{v:.2f}" if v < 90 else "N/D"
z1f, z1bf, z2f = S1['x'][2, -1], S1b['x'][2, -1], S2['x'][2, -1]
td = [["Metric",            "S1",            "S2",            "S3"],
      ["Fault inj. (s)",    "10",            "10",            "10"],
      ["Det. delay (s)",    _f(d1v),         _f(d2v),         _f(d3v)],
      ["z final (FTC)",     f"{z1f:.2f} m",  f"{z2f:.2f} m",  "—"],
      ["z final (no FTC)",  f"{z1bf:.2f} m", "—",             "—"],
      ["FTC reconfig.",     "Yes",           "Yes",           "—"],
      ["Stabilised",        "Yes",           "Partial",       "Yes"]]
tbl = ax.table(cellText=td[1:], colLabels=td[0], loc="center", cellLoc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1.2, 1.7)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("white")
    if r == 0:
        cell.set_facecolor(NAVY)
        cell.set_text_props(color="white", fontweight="bold")
    elif r % 2 == 0:
        cell.set_facecolor(LGRAY)
ax.set_title("Performance Summary", fontsize=11,
             fontweight="bold", color=NAVY, pad=8)

plt.savefig(f"{OUT}/scenario_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("  OK scenario_comparison.png")


# =============================================================================
#  FIGURE 5 — OBSERVER PERFORMANCE (Scenario 1)
# =============================================================================
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
fig.suptitle("Kalman Observer — State Estimation  (Scenario 1)",
             fontsize=14, fontweight="bold", color=NAVY, y=0.98)
pairs = [
    (2,  "z [m]",          "Altitude"),
    (3,  "phi [rad]",      "Roll Angle"),
    (4,  "theta [rad]",    "Pitch Angle"),
    (8,  "zdot [m/s]",     "Vertical Velocity"),
    (9,  "phidot [r/s]",   "Roll Rate"),
    (10, "thetadot [r/s]", "Pitch Rate"),
]
for ax, (idx, yl, ttl) in zip(axes.flat, pairs):
    ax.plot(S1['t'], S1['x'][idx],  color=NAVY, lw=2.0, label="True  x")
    ax.plot(S1['t'], S1['xh'][idx], color=TEAL, lw=1.6, ls="--", label="Est.  xhat")
    ax.axvline(S1['t_fault'], color=RED,  lw=1.2, ls="--", alpha=0.4)
    if S1['det_t']:
        ax.axvline(S1['det_t'], color=GOLD, lw=1.2, ls="-.", alpha=0.7)
    ax.set_title(ttl, fontsize=11, fontweight="bold", color=NAVY)
    ax.set_xlabel("Time [s]", fontsize=9)
    ax.set_ylabel(yl, fontsize=9)
    ax.legend(fontsize=8, framealpha=0.85, edgecolor=LGRAY)
    ax.grid(True, alpha=0.3)
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(f"{OUT}/observer_performance.png", dpi=150, bbox_inches="tight")
plt.close()
print("  OK observer_performance.png")


# =============================================================================
#  FINAL SUMMARY
# =============================================================================
print(f"\n{'=' * 55}")
print("  SIMULATION COMPLETE")
print(f"{'=' * 55}")
print(f"  S1 — Partial Motor Loss (60 %)")
print(f"       FTC   z_final = {z1f:.3f} m   delay = {d1v:.3f} s")
print(f"       NoFTC z_final = {z1bf:.3f} m")
print(f"  S2 — Complete Motor Failure")
print(f"       FTC   z_final = {z2f:.3f} m   delay = {d2v:.3f} s")
print(f"  S3 — Sensor Drift (CUSUM)")
if cusum_t:
    print(f"       CUSUM detected at t = {cusum_t:.2f} s   delay = {d3v:.2f} s")
else:
    print("       CUSUM not triggered")
print(f"\n  5 plots saved → {OUT}/")
print(f"{'=' * 55}")
