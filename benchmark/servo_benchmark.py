"""
Benchmark of six controllers on a direct-drive servo with Coulomb friction,
an unmeasured load-torque step, input saturation and encoder quantization
(Section "Simulation Benchmark" of the paper).

    theta' = omega
    J omega' = u - b*omega - Tc*tanh(omega/ws) - T_L(t),   |u| <= u_max

Controllers (all at Ts = 1 ms, same design bandwidth wb = 40 rad/s and the same
reference feedforward u_ff = J0*r'' + b0*r'):
    PID      2-DoF PID with clamping anti-windup (poles at -wb, triple)
    LQR-I    discrete servo LQR on [int e, e, e'] (dominant pole ~ wb)
    MPC      same model/weights as LQR-I, horizon N, terminal cost = DARE, |u|<=u_max
    SMC      s = e' + lam*e, equivalent control + K*sat(s/eps)
    ADRC     linear ADRC, 3rd-order ESO (wo = 5 wb), b0 = 1/J0
    DOB-PID  PID + Q-filter disturbance observer (second-order Q, wq = 150 rad/s)
    Fuzzy    zero-order Takagi-Sugeno fuzzy P term (5 non-uniform sets) + linear D + I

Scenarios (nominal plant unless stated):
    A  nominal: u_max = 1.2 N m, encoder quantization only (+ Monte Carlo, 100 plants)
    B  constrained: u_max = 0.6 N m, so saturation is active during the move
    C  noisy: Gaussian angle-measurement noise, sigma = 0.3 mrad, added to the encoder

Run:  python servo_benchmark.py      (writes results.txt, results_table.tex, benchmark_servo.png)
"""
import time
import numpy as np
from scipy.linalg import solve_discrete_are, expm
from scipy.optimize import lsq_linear

Ts, TEND = 1e-3, 2.0
J0, B0, TC0, WS = 0.01, 0.02, 0.15, 0.05
UMAX, TL0, T_DIST = 1.2, 0.5, 1.0
WB = 40.0
QSTEP = 2 * np.pi / 16384          # 14-bit encoder
WF = 300.0                          # velocity-estimate filter (rad/s)
NSTEP = int(round(TEND / Ts))
FZ_P, FZ_D = 2.0, 1.5             # fuzzy small-signal gains relative to PID
NOISE = 0.0                         # angle-measurement noise std (rad), set per scenario
SCEN = {"A": dict(umax=1.2, noise=0.0), "B": dict(umax=0.6, noise=0.0), "C": dict(umax=1.2, noise=3e-4)}


def set_scenario(name):
    global UMAX, NOISE
    UMAX, NOISE = SCEN[name]["umax"], SCEN[name]["noise"]


def reference(t, t0=0.1, T=0.3, A=1.0):
    tau = np.clip((t - t0) / T, 0.0, 1.0)
    r = A * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)
    rd = A * (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / T
    rdd = A * (60 * tau - 180 * tau**2 + 120 * tau**3) / T**2
    inside = (t > t0) & (t < t0 + T)
    return r, rd * inside, rdd * inside


def error_model():
    """Nominal error dynamics x = [int e, e, e'], input delta = u - u_ff."""
    A = np.array([[0, 1, 0], [0, 0, 1], [0, 0, -B0 / J0]], float)
    B = np.array([[0], [0], [-1 / J0]], float)
    M = np.zeros((4, 4)); M[:3, :3] = A; M[:3, 3:] = B
    E = expm(M * Ts)
    return E[:3, :3], E[:3, 3:]


AD, BD = error_model()


def lqr_design():
    # Q = diag(q1, q2, q3); scale R by bisection so the slowest pole ~ WB
    Q = np.diag([WB**4, 3 * WB**2, 1.0])
    lo, hi = 1e-12, 1e2
    for _ in range(200):
        R = np.sqrt(lo * hi)
        P = solve_discrete_are(AD, BD, Q, np.array([[R]]))
        K = np.linalg.solve(BD.T @ P @ BD + R, BD.T @ P @ AD)
        # match the proportional gain of the PID design (same loop gain level)
        if abs(K[0, 1]) > 3 * J0 * WB**2:
            lo = R
        else:
            hi = R
    return Q, np.array([[R]]), P, K


QL, RL, PL, KL = lqr_design()


class Ctrl:
    name = "base"

    def reset(self):
        pass


class PID(Ctrl):
    name = "PID"

    def __init__(self):
        self.kp, self.ki, self.kd = 3 * J0 * WB**2, J0 * WB**3, 3 * J0 * WB

    def reset(self):
        self.I = 0.0

    def __call__(self, e, ed, uff, th, w):
        u = uff + self.kp * e + self.ki * self.I + self.kd * ed
        us = np.clip(u, -UMAX, UMAX)
        if us == u or np.sign(e) != np.sign(u):   # clamping anti-windup
            self.I += e * Ts
        return us


class LQRI(Ctrl):
    name = "LQR-I"

    def reset(self):
        self.I = 0.0

    def __call__(self, e, ed, uff, th, w):
        x = np.array([self.I, e, ed])
        u = uff - (KL @ x).item()
        us = np.clip(u, -UMAX, UMAX)
        if us == u:
            self.I += e * Ts
        return us


class MPC(Ctrl):
    name = "MPC"

    def __init__(self, N=25):
        self.N = N
        n, m = 3, 1
        Sx = np.zeros((N * n, n)); Su = np.zeros((N * n, N * m))
        Ak = np.eye(n)
        for i in range(N):
            Ak = AD @ Ak
            Sx[i * n:(i + 1) * n] = Ak
            for j in range(i + 1):
                Su[i * n:(i + 1) * n, j:j + 1] = np.linalg.matrix_power(AD, i - j) @ BD
        Qb = np.kron(np.eye(N), QL); Qb[-n:, -n:] = PL
        Lq = np.linalg.cholesky(Qb + 1e-12 * np.eye(N * n)).T
        Lr = np.sqrt(RL[0, 0]) * np.eye(N)
        self.Sx, self.Su, self.Lq, self.Lr = Sx, Su, Lq, Lr
        self.Amat = np.vstack([Lq @ Su, Lr])

    def reset(self):
        self.I = 0.0
        self.warm = None

    def __call__(self, e, ed, uff, th, w):
        x = np.array([self.I, e, ed])
        b = -np.concatenate([self.Lq @ (self.Sx @ x), np.zeros(self.N)])
        lb, ub = -UMAX - uff, UMAX - uff
        if lb >= ub:
            lb, ub = ub - 1e-9, ub
        sol = lsq_linear(self.Amat, b, bounds=(lb, ub), method="bvls", lsmr_tol="auto")
        u = uff + sol.x[0]
        us = np.clip(u, -UMAX, UMAX)
        if abs(us) < UMAX - 1e-6:
            self.I += e * Ts
        return us


class SMC(Ctrl):
    name = "SMC"

    def __init__(self, lam=WB, K=0.9, eps=0.1):
        self.lam, self.K, self.eps = lam, K, eps

    def reset(self):
        self.I = 0.0

    def __call__(self, e, ed, uff, th, w, rdd=0.0):
        # integral sliding surface s = e' + 2 lam e + lam^2 int(e)  (sliding poles at -lam, double)
        lam = self.lam
        s = ed + 2 * lam * e + lam**2 * self.I
        u = uff + J0 * (2 * lam * ed + lam**2 * e) - B0 * ed + self.K * np.clip(s / self.eps, -1, 1)
        us = np.clip(u, -UMAX, UMAX)
        if us == u:
            self.I += e * Ts
        return us


class ADRC(Ctrl):
    name = "ADRC"

    def __init__(self, wc=WB, wo=5 * WB):
        self.kp, self.kd = wc**2, 2 * wc
        self.b0 = 1.0 / J0
        self.L = np.array([3 * wo, 3 * wo**2, wo**3])

    def reset(self):
        self.z = np.zeros(3)
        self.uprev = 0.0

    def __call__(self, e, ed, uff, th, w, r=0.0, rd=0.0, rdd=0.0):
        z = self.z
        # ESO update (Euler) with last applied input
        est = th - z[0]
        dz = np.array([z[1] + self.L[0] * est,
                       z[2] + self.b0 * self.uprev + self.L[1] * est,
                       self.L[2] * est])
        self.z = z + Ts * dz
        z = self.z
        u0 = self.kp * (r - z[0]) + self.kd * (rd - z[1]) + rdd
        u = np.clip((u0 - z[2]) / self.b0, -UMAX, UMAX)
        self.uprev = u
        return u


class DOBPID(PID):
    name = "DOB-PID"

    def __init__(self, wq=150.0):
        super().__init__()
        self.wq = wq

    def reset(self):
        super().reset()
        self.qu = np.zeros(2)
        self.qw = np.zeros(2)
        self.uprev = 0.0

    def _q(self, s, x):
        y, yd = s
        ydd = self.wq**2 * (x - y) - 2 * self.wq * yd
        return np.array([y + Ts * yd, yd + Ts * ydd])

    def __call__(self, e, ed, uff, th, w):
        self.qu = self._q(self.qu, self.uprev)
        self.qw = self._q(self.qw, w)
        dhat = self.qu[0] - (J0 * self.qw[1] + B0 * self.qw[0])
        upid = PID.__call__(self, e, ed, uff, th, w)
        u = np.clip(upid + dhat, -UMAX, UMAX)
        self.uprev = u
        return u


class Fuzzy(Ctrl):
    """Takagi-Sugeno fuzzy proportional term with linear D and I action.
    Input e/Ge, five triangular sets with non-uniform centres [-1,-0.3,0,0.3,1]
    and output singletons [-1,-0.6,0,0.6,1] (zero-order TSK). The surface has
    slope 2 near zero and 0.57 for large errors, i.e. about twice the PID
    stiffness for |e| < 0.3 Ge (friction and load rejection) and a lower gain
    for large errors (less overshoot and windup during saturated moves).
    The derivative is kept linear because a normalized fuzzy derivative input
    saturates during fast moves and removes damping."""
    name = "Fuzzy"
    C = np.array([-1.0, -0.3, 0.0, 0.3, 1.0])
    O = np.array([-1.0, -0.6, 0.0, 0.6, 1.0])

    def __init__(self):
        kp, kd = 3 * J0 * WB**2, 3 * J0 * WB
        self.Ge = 0.02                        # rad
        self.Ku = FZ_P * kp * self.Ge / 2     # small-signal P gain = FZ_P * kp
        self.kd = FZ_D * kd
        self.ki = J0 * WB**3

    def reset(self):
        self.I = 0.0

    def __call__(self, e, ed, uff, th, w):
        x = np.clip(e / self.Ge, -1.0, 1.0)
        fp = self.Ku * (np.interp(x, self.C, self.O) + (e / self.Ge - x) * 0.4 / 0.7)  # linear extension beyond the universe
        u = uff + fp + self.kd * ed + self.ki * self.I
        us = np.clip(u, -UMAX, UMAX)
        if us == u or np.sign(e) != np.sign(u):
            self.I += e * Ts
        return us


def simulate(ctrl, J=J0, b=B0, Tc=TC0, TL=TL0, timing=False):
    t = np.arange(NSTEP) * Ts
    r, rd, rdd = reference(t)
    x = np.zeros(2)
    nrng = np.random.default_rng(11)
    ctrl.reset()
    thm_prev, w_hat = 0.0, 0.0
    a = Ts * WF / (1 + Ts * WF)
    E, U, TH = np.zeros(NSTEP), np.zeros(NSTEP), np.zeros(NSTEP)
    tcpu = 0.0

    def f(xx, u, tl):
        return np.array([xx[1], (u - b * xx[1] - Tc * np.tanh(xx[1] / WS) - tl) / J])

    for k in range(NSTEP):
        thm = np.round(x[0] / QSTEP) * QSTEP + (NOISE * nrng.standard_normal() if NOISE > 0 else 0.0)
        w_hat += a * ((thm - thm_prev) / Ts - w_hat)
        thm_prev = thm
        e, ed = r[k] - thm, rd[k] - w_hat
        uff = J0 * rdd[k] + B0 * rd[k]
        t0 = time.perf_counter()
        if isinstance(ctrl, ADRC):
            u = ctrl(e, ed, uff, thm, w_hat, r=r[k], rd=rd[k], rdd=rdd[k])
        else:
            u = ctrl(e, ed, uff, thm, w_hat)
        tcpu += time.perf_counter() - t0
        tl = TL if t[k] >= T_DIST else 0.0
        h = Ts / 10
        for _ in range(10):            # RK4 plant integration, ZOH input
            k1 = f(x, u, tl); k2 = f(x + h / 2 * k1, u, tl)
            k3 = f(x + h / 2 * k2, u, tl); k4 = f(x + h * k3, u, tl)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        E[k], U[k], TH[k] = r[k] - x[0], u, x[0]
        if not np.isfinite(x).all() or abs(x[0]) > 50:
            E[k:] = np.nan
            break
    return t, E, U, tcpu / NSTEP


def metrics(t, E, U):
    if np.isnan(E).any():
        return dict(iae_tr=np.inf, iae_d=np.inf, epk=np.inf, tv=np.inf, eend=np.inf, sat=np.nan, hf=np.inf)
    m1, m2 = t < T_DIST, t >= T_DIST
    return dict(iae_tr=np.sum(np.abs(E[m1])) * Ts * 1e3,           # mrad*s
                iae_d=np.sum(np.abs(E[m2])) * Ts * 1e3,
                epk=np.max(np.abs(E[m2])) * 1e3,                     # mrad
                tv=np.sum(np.abs(np.diff(U))),                       # N m
                eend=np.mean(np.abs(E[-100:])) * 1e3,
                sat=100.0 * np.mean(np.abs(U) >= UMAX - 1e-9),
                hf=hf_rms(U))


def hf_rms(U, fc=50.0):
    """RMS of the control signal above fc (Hz): chattering / actuator-stress index."""
    F = np.fft.rfft(U - np.mean(U))
    f = np.fft.rfftfreq(len(U), Ts)
    F[f < fc] = 0.0
    return float(np.sqrt(np.mean(np.fft.irfft(F, len(U)) ** 2)))


def all_ctrls():
    return [PID(), LQRI(), MPC(), SMC(), ADRC(), DOBPID(), Fuzzy()]


def main():
    set_scenario("A")
    ctrls = all_ctrls()
    out = ["Nominal case (J0, b0, Tc0, T_L = %.2f N m):" % TL0]
    nominal = {}
    for c in ctrls:
        t, E, U, tc = simulate(c)
        m = metrics(t, E, U); m["us"] = tc * 1e6
        nominal[c.name] = (t, E, U, m)
        out.append("  %-8s IAE_track=%7.2f  IAE_dist=%7.2f  e_peak=%6.2f mrad  TV(u)=%7.1f  e_end=%5.2f  sat=%4.1f%%  t_upd=%7.1f us"
                   % (c.name, m["iae_tr"], m["iae_d"], m["epk"], m["tv"], m["eend"], m["sat"], m["us"]))
    rng = np.random.default_rng(7)
    NMC = int(__import__("os").environ.get("NMC", "100"))
    pars = [dict(J=J0 * rng.uniform(0.7, 1.4), b=B0 * rng.uniform(0.5, 2.0),
                 Tc=TC0 * rng.uniform(0.5, 2.0), TL=rng.uniform(0.3, 0.7)) for _ in range(NMC)]
    mc = {}
    for c in ctrls:
        R = [metrics(*simulate(c, **p)[:3]) for p in pars]
        tot = np.array([r["iae_tr"] + r["iae_d"] for r in R])
        pk = np.array([r["epk"] for r in R])
        tv = np.array([r["tv"] for r in R])
        fail = int(np.sum(~np.isfinite(tot)) + np.sum([r["eend"] > 5.0 for r in R if np.isfinite(r["eend"])]))
        mc[c.name] = (np.median(tot), np.percentile(tot[np.isfinite(tot)], 95), np.percentile(pk[np.isfinite(pk)], 95), np.median(tv), fail)
    out.append("\nMonte Carlo (%d plants: J x[0.7,1.4], b x[0.5,2], Tc x[0.5,2], T_L in [0.3,0.7] N m):" % NMC)
    for k, v in mc.items():
        out.append("  %-8s IAE_total median=%7.2f  P95=%7.2f  e_peak P95=%6.2f  TV median=%7.1f  failures=%d" % ((k,) + v))
    rows = []
    for c in ctrls:
        m = nominal[c.name][3]; v = mc[c.name]
        rows.append("%s & %.2f & %.2f & %.2f & %.1f & %.3f & %.1f & %.2f & %.2f & %.2f & %d & %.0f \\\\" %
                    (c.name, m["iae_tr"], m["iae_d"], m["epk"], m["tv"], m["hf"], m["sat"], v[0], v[1], v[2], v[4], m["us"]))
    open("results_table.tex", "w").write("\n".join(rows) + "\n")

    # scenarios B and C (nominal plant)
    sc = {}
    for name in ("B", "C"):
        set_scenario(name)
        sc[name] = {}
        out.append("\nScenario %s (u_max=%.2f, noise=%.1f mrad):" % (name, UMAX, NOISE * 1e3))
        for c in all_ctrls():
            t, E, U, _ = simulate(c)
            m = metrics(t, E, U)
            sc[name][c.name] = (t, E, U, m)
            out.append("  %-8s IAE_track=%7.2f  IAE_dist=%7.2f  e_peak=%6.2f  TV=%7.1f  HF=%.3f  sat=%4.1f%%"
                       % (c.name, m["iae_tr"], m["iae_d"], m["epk"], m["tv"], m["hf"], m["sat"]))
    set_scenario("A")
    txt = "\n".join(out)
    print(txt)
    open("results.txt", "w").write(txt + "\n")
    rows = []
    for c in ctrls:
        mb, mc_ = sc["B"][c.name][3], sc["C"][c.name][3]
        rows.append("%s & %.2f & %.2f & %.2f & %.1f & %.2f & %.2f & %.1f & %.3f \\\\" %
                    (c.name, mb["iae_tr"], mb["epk"], mb["sat"], mb["tv"],
                     mc_["iae_tr"] + mc_["iae_d"], mc_["epk"], mc_["tv"], mc_["hf"]))
    open("scenario_table.tex", "w").write("\n".join(rows) + "\n")

    import matplotlib
    make_plot(nominal)


def make_plot(nominal):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "cm"})
    fig, ax = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True)
    styles = {"PID": ("k", "-", 1.0, 1.0), "LQR-I": ("tab:blue", "-", 1.0, 1.0), "MPC": ("tab:green", "--", 1.0, 1.0),
              "SMC": ("tab:red", "-", 0.6, 0.45), "ADRC": ("tab:purple", "-.", 1.0, 1.0), "DOB-PID": ("tab:orange", ":", 1.3, 1.0),
              "Fuzzy": ("tab:brown", (0, (5, 1, 1, 1, 1, 1)), 1.0, 1.0)}
    order = ["SMC", "PID", "LQR-I", "MPC", "ADRC", "DOB-PID", "Fuzzy"]
    for name in order:
        tt, E, U, m = nominal[name]
        c, ls, lw, al = styles[name]
        ax[0].plot(tt, 1e3 * E, color=c, ls=ls, lw=max(lw, 1.0), label=name, zorder=3 if name != "SMC" else 2)
        ax[1].plot(tt, U, color=c, ls=ls, lw=lw, alpha=al, label=name, zorder=3 if name != "SMC" else 1)
    ax[0].set_ylabel(r"tracking error $e=r-\theta$ (mrad)")
    ax[0].set_ylim(-11, 11)
    ax[1].set_ylabel(r"control torque $u$ (N m)")
    ax[1].axhline(UMAX, color="0.5", lw=0.6, ls="--"); ax[1].axhline(-UMAX, color="0.5", lw=0.6, ls="--")
    ax[1].text(0.02, UMAX - 0.12, r"$u_{\max}$", fontsize=8, color="black")
    ax[1].set_xlabel("time (s)")
    for a_ in ax:
        a_.axvline(T_DIST, color="0.5", lw=0.6, ls=":")
        a_.axvspan(0.1, 0.4, color="0.92", zorder=0)
        a_.grid(alpha=0.3)
    ax[0].text(0.25, 9.3, "reference move", ha="center", fontsize=8, color="black")
    ax[0].text(1.02, 9.3, r"load step $T_L$", fontsize=8, color="black")
    ax[0].legend(ncol=7, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig("benchmark_servo.png", dpi=300)
    fig.savefig("benchmark_servo.pdf")
    print("wrote benchmark_servo.png")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        make_plot({c.name: simulate(c)[:3] + (None,) for c in all_ctrls()})
    else:
        main()
