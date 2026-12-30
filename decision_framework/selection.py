"""
Reproducible two-stage controller-selection framework (Section 8 of the paper).

Stage 1: structural triggers -> augmentations (feedforward, cascade, ratio, Smith,
         PR, repetitive, ILC, DOB, state estimators).  Not scored.
Stage 2: every *base* feedback method M_k has a capability profile
         p_k = [r1, c2, c3, c4, c5, c6, r7, c8]  (ordinal levels 1..3)
         r1 : minimum model knowledge required        (supply criterion)
         c2 : highest performance demand it can meet  (demand criterion)
         c3 : highest coupling level it can handle    (demand criterion)
         c4 : highest nonlinearity level              (demand criterion)
         c5 : highest uncertainty/disturbance level   (demand criterion)
         c6 : highest constraint level                (demand criterion)
         r7 : minimum computing resources required    (supply criterion)
         c8 : highest control-signal smoothness level  (demand criterion)
         The application is described by P = [C1..C8] on the same scales.

Compatibility  g_i = max(0, 1 - delta_i / 2), delta_i = shortfall in levels
         supply criteria (i = 1, 7): delta_i = max(0, r_i - C_i)
         demand criteria (i = 2..6, 8): delta_i = max(0, C_i - c_i)
Screening:  M_k is eligible only if g_i > 0 for every i (no two-level shortfall).
Score:      S(M_k) = sum_i w_i g_i,  sum_i w_i = 1.
Parsimony:  among eligible methods with S >= S_max - EPS, recommend the one with
            the lowest implementation difficulty d, then the lowest r7, then highest S.

Run:  python selection.py         (prints results and writes out/*.tex)
"""
import os
import numpy as np

EPS = 0.05
CRIT = ["C1 model", "C2 perf.", "C3 coupling", "C4 nonlin.", "C5 uncert.", "C6 constr.", "C7 compute", "C8 smooth."]
SUPPLY = {0, 6}
DIFF = {1: "Basic", 2: "Moderate", 3: "Advanced", 4: "Very difficult"}
MODEL = {1: "No", 2: "Partial", 3: "Yes"}

# (id, name, variants, section-label, A/D, difficulty, robustness, role, profile or trigger, model-text override)
METHODS = [
    ("M1", "On-Off", "relay, hysteresis band", "sec:pid", "A/D", 1, "Low", "base", (1, 1, 1, 2, 1, 2, 1, 1), None),
    ("M2", "PID family", "P, PI, PD, PID; filtered $D$, 2-DoF", "sec:pid", "A/D", 1, "Low--Moderate", "base", (1, 2, 2, 1, 2, 1, 1, 3), None),
    ("M3", "Lead--lag compensation", "lead, lag, lead--lag", "sec:leadlag", "A/D", 2, "Moderate", "base", (2, 2, 1, 1, 2, 1, 1, 3), None),
    ("M4", "Proportional-resonant (PR)", "single/multi-resonant", "sec:pr", "A/D", 2, "Moderate", "aug", "periodic signal, known frequency", "Partial"),
    ("M5", "Feedforward", "static, dynamic", "sec:ffcascade", "A/D", 2, "Moderate--High", "aug", "measurable disturbance", "Yes"),
    ("M6", "Cascade", "two-/multi-level", "sec:ffcascade", "A/D", 2, "Moderate", "aug", "measurable fast inner variable", "Partial"),
    ("M7", "Ratio", "flow/feed ratio", "sec:ffcascade", "A/D", 2, "Moderate", "aug", "streams in fixed proportion", "No"),
    ("M8", "Smith predictor", "filtered, modified", "sec:smith", "A/D", 2, "Moderate", "aug", "dominant dead time", "Yes"),
    ("M9", "IMC", "IMC-PID", "sec:smith", "A/D", 2, "Moderate--High", "base", (2, 2, 1, 1, 2, 1, 1, 3), None),
    ("M10", "State feedback by pole placement", "Ackermann, tracking gain $N$", "sec:statefb", "D", 3, "Low--Moderate", "base", (3, 2, 3, 1, 1, 1, 2, 3), None),
    ("M11", "LQR", "servo LQR with integral", "sec:lqr", "D", 3, "Moderate", "base", (3, 3, 3, 1, 2, 1, 2, 3), None),
    ("M12", "LQG", "LQR + Kalman filter", "sec:lqr", "D", 4, "Moderate", "base", (3, 3, 3, 1, 1, 1, 2, 3), None),
    ("M13", "MPC", "linear, incremental", "sec:mpc", "D", 3, "High", "base", (3, 3, 3, 2, 2, 3, 2, 3), None),
    ("M14", "$H_\\infty$ control", "mixed sensitivity, loop shaping", "sec:hinf", "D", 4, "Very High", "base", (2, 2, 3, 1, 3, 1, 2, 3), None),
    ("M15", "$\\mu$-synthesis", "D--K iteration", "sec:hinf", "D", 4, "Very High", "base", (2, 3, 3, 1, 3, 1, 2, 3), None),
    ("M16", "QFT", "SISO, 2-DoF", "sec:qft", "D", 4, "High", "base", (2, 2, 1, 2, 3, 1, 1, 3), None),
    ("M17", "Disturbance-observer-based control (DOB)", "$Q$-filter DOB", "sec:dob", "A/D", 2, "High", "aug", "unmeasured low-freq.\\ disturbance", "Partial"),
    ("M18", "ADRC", "linear ADRC, ESO", "sec:dob", "D", 2, "High", "base", (1, 2, 2, 2, 3, 1, 1, 2), None),
    ("M19", "MRAC", "Lyapunov, MIT rule", "sec:mrac", "D", 3, "High", "base", (2, 2, 2, 2, 2, 1, 2, 2), None),
    ("M20", "Self-tuning regulator", "indirect (RLS)", "sec:mrac", "D", 3, "Moderate--High", "base", (2, 2, 1, 2, 2, 1, 2, 2), None),
    ("M21", "Gain scheduling / LPV", "classical, polytopic LPV", "sec:lpv", "D", 2, "Moderate", "base", (2, 2, 3, 2, 2, 1, 2, 3), None),
    ("M22", "Iterative learning control (ILC)", "P-type, $Q$-filtered", "sec:ilc", "D", 2, "Moderate", "aug", "repeated finite-duration task", "Partial"),
    ("M23", "Repetitive control (RC)", "plug-in RC", "sec:ilc", "D", 3, "Moderate", "aug", "periodic signal, many harmonics", "Partial"),
    ("M24", "Sliding mode control", "boundary layer", "sec:smc", "D", 3, "Very High", "base", (2, 2, 2, 3, 3, 1, 1, 1), None),
    ("M25", "Backstepping", "integrator, adaptive", "sec:backstepping", "D", 4, "High", "base", (3, 2, 2, 3, 2, 1, 2, 2), None),
    ("M26", "Feedback linearization", "input--output, input--state", "sec:fbl", "D", 3, "Moderate", "base", (3, 3, 3, 3, 1, 1, 2, 2), None),
    ("M27", "Lyapunov (CLF) design", "Sontag formula, CLF-QP", "sec:lyapunov", "D", 3, "High", "base", (3, 2, 2, 3, 2, 2, 2, 2), None),
    ("M28", "Fuzzy logic control", "Mamdani, Takagi--Sugeno/PDC", "sec:fuzzy", "D", 2, "Moderate", "base", (1, 2, 2, 3, 2, 1, 1, 3), None),
    ("M29", "Neural network control", "inverse, NARMA-L2, adaptive", "sec:ann", "D", 3, "Data-dependent", "base", (1, 2, 3, 3, 2, 1, 2, 2), None),
    ("M30", "ANFIS", "first-order TSK", "sec:anfis", "D", 3, "Data-dependent", "base", (1, 2, 2, 3, 2, 1, 2, 2), None),
    ("M31", "Reinforcement learning", "Q-learning, DQN, PPO", "sec:rl", "D", 4, "Data-dependent", "base", (1, 3, 3, 3, 2, 1, 3, 1), None),
]
ESTIMATORS = [
    ("E1", "Luenberger observer", "full/reduced order", "sec:statefb", "D", 3, "Moderate", "aug", "states not measured", "Yes"),
    ("E2", "Kalman filter", "discrete, steady-state", "sec:statefb", "D", 3, "High", "aug", "states not measured, stochastic noise", "Yes"),
]
BASE = [m for m in METHODS if m[7] == "base"]

CASES = {
    "USV trajectory tracking": dict(P=[3, 3, 3, 2, 2, 3, 2, 2],
                                    w=[0.10, 0.10, 0.15, 0.10, 0.10, 0.25, 0.10, 0.10]),
    "Direct-drive servo with load-torque steps": dict(P=[3, 3, 1, 3, 3, 1, 1, 2],
                                                      w=[0.05, 0.15, 0.05, 0.20, 0.20, 0.05, 0.15, 0.15]),
}

# ---------------------------------------------------------------- core rules
def shortfall(profile, P):
    return np.array([max(0, p - c) if i in SUPPLY else max(0, c - p)
                     for i, (p, c) in enumerate(zip(profile, P))], float)


COMPAT = {
    "linear": lambda d: np.maximum(0.0, 1.0 - d / 2.0),        # baseline, Eq. (compat)
    "soft": lambda d: np.where(d >= 2, 0.0, 1.0 - d / 3.0),    # one-level shortfall -> 2/3
    "quadratic": lambda d: np.where(d >= 2, 0.0, 1.0 - (d / 2.0) ** 2),  # -> 3/4
    "strict": lambda d: np.where(d >= 2, 0.0, 1.0 - 0.75 * d),  # -> 1/4
}


def gvec(profile, P, rule="linear"):
    return COMPAT[rule](shortfall(profile, P))


def evaluate(P, w, rule="linear", eps=EPS, profiles=None, agg="sum"):
    w = np.asarray(w, float)
    rows = []
    for m in BASE:
        prof = profiles[m[0]] if profiles else m[8]
        delta = shortfall(prof, P)
        g = COMPAT[rule](delta)
        rows.append(dict(id=m[0], name=m[1], g=g, S=float(g @ w), eligible=bool(np.all(delta < 2)),
                         d=m[5], r7=prof[6]))
    elig = [r for r in rows if r["eligible"]]
    if agg == "topsis":
        # TOPSIS on the compatibility matrix of eligible methods (ideal = all ones)
        G = np.array([r["g"] for r in elig]) * w
        ideal, anti = w * 1.0, w * 0.0
        for r, gi in zip(elig, G):
            dp, dm = np.linalg.norm(gi - ideal), np.linalg.norm(gi - anti)
            r["S"] = dm / (dp + dm) if dp + dm > 0 else 1.0
    smax = max(r["S"] for r in elig)
    near = [r for r in elig if r["S"] >= smax - eps - 1e-12]
    best = sorted(near, key=lambda r: (r["d"], r["r7"], -r["S"]))[0]
    # exact ties after all parsimony keys form a joint recommendation
    best["joint"] = [r["id"] for r in near if r["d"] == best["d"] and r["r7"] == best["r7"]
                     and abs(r["S"] - best["S"]) < 1e-9]
    return rows, best


def sensitivity(P, w, n=10000, kappa=40.0, seed=1):
    rng = np.random.default_rng(seed)
    w = np.asarray(w, float)
    _, best = evaluate(P, w)
    counts = {}
    for _ in range(n):
        _, b = evaluate(P, rng.dirichlet(kappa * w))
        k = "+".join(best["joint"]) if b["id"] in best["joint"] else b["id"]
        counts[k] = counts.get(k, 0) + 1
    oat = []
    for i in range(len(P)):
        for s in (-1, 1):
            Q = list(P)
            Q[i] += s
            if 1 <= Q[i] <= 3:
                _, b = evaluate(Q, w)
                oat.append((CRIT[i].split()[0], s, "+".join(best["joint"]) if b["id"] in best["joint"] else b["id"]))
    return "+".join(best["joint"]), counts, oat


def weight_share(P, w, kappa, n=10000, seed=1):
    rng = np.random.default_rng(seed)
    joint = evaluate(P, w)[1]["joint"]
    k = sum(evaluate(P, rng.dirichlet(kappa * np.asarray(w)))[1]["id"] in joint for _ in range(n))
    return 100.0 * k / n


def profile_perturbation(P, w, prob=0.15, n=5000, seed=2):
    """Each profile entry of each base method moves one level up or down with
    probability `prob` (clipped to 1..3). Returns the share of samples that keep
    the nominal recommendation and the distribution of recommendations."""
    rng = np.random.default_rng(seed)
    joint = evaluate(P, w)[1]["joint"]
    counts = {}
    for _ in range(n):
        prof = {}
        for m in BASE:
            p = np.array(m[8])
            flip = rng.random(len(p)) < prob
            p = np.clip(p + flip * rng.choice([-1, 1], len(p)), 1, 3)
            prof[m[0]] = tuple(int(v) for v in p)
        b = evaluate(P, w, profiles=prof)[1]["id"]
        counts[b] = counts.get(b, 0) + 1
    return 100.0 * sum(v for k, v in counts.items() if k in joint) / n, counts


def J(b):
    return "+".join(b["joint"])


def robustness(P, w):
    res = {"base": J(evaluate(P, w)[1]), "joint": evaluate(P, w)[1]["joint"]}
    for rule in ("soft", "quadratic", "strict"):
        res[rule] = J(evaluate(P, w, rule=rule)[1])
    res["topsis"] = J(evaluate(P, w, agg="topsis")[1])
    res["eps0"] = J(evaluate(P, w, eps=0.0)[1])
    res["eps10"] = J(evaluate(P, w, eps=0.10)[1])
    res["k10"] = weight_share(P, w, 10.0)
    res["k160"] = weight_share(P, w, 160.0)
    res["prof"], res["prof_counts"] = profile_perturbation(P, w)
    res["c8off"] = J(evaluate(P[:7] + [1], w)[1])   # criterion C8 switched off
    return res


# ---------------------------------------------------------------- tables
def name_of(mid):
    return next(m[1] for m in METHODS if m[0] == mid)


def fmt(x):
    return ("%.2f" % x).rstrip("0").rstrip(".") if x not in (0, 1) else ("%d" % x)


def master_table():
    L = []
    for m in METHODS + ESTIMATORS:
        mid, name, var, sec, ad, d, rob, role, prof, model = m
        if role == "base":
            model = MODEL[prof[0]]
            profile = " & ".join(str(v) for v in prof)
        else:
            profile = "\\multicolumn{8}{c}{\\textit{Stage~1 augmentation}}"
        L.append("%s & %s {\\tiny(%s)} & \\ref{%s} & %s & %s & %s & %s & %s \\\\" %
                 (mid, name, var, sec, ad, str(d), model,
                  rob.replace("Moderate", "Mod.").replace("Very High", "Very high").replace("Data-dependent", "Data-dep."),
                  profile))
        if mid == "M31":
            L.append("\\midrule")
    return "\n".join(L)


def case_table():
    L = []
    NC = 11
    for cname, c in CASES.items():
        rows, best = evaluate(c["P"], c["w"])
        bid, counts, oat = sensitivity(c["P"], c["w"])
        n = sum(counts.values())
        L.append("\\multicolumn{%d}{@{}>{\\raggedright\\arraybackslash}p{0.97\\textwidth}}{\\textbf{%s}: $\\mathbf{a}=[%s]^T$, $\\mathbf{w}=[%s]$} \\\\" %
                 (NC, cname, ",".join(map(str, c["P"])), ",".join("%.2f" % x for x in c["w"])))
        rows = sorted(rows, key=lambda r: (-r["eligible"], -r["S"], r["d"]))
        shown = [r for r in rows if r["eligible"]][:6] + \
                [r for r in rows if not r["eligible"] and r["id"] in ("M2", "M11", "M14", "M26")]
        for r in shown:
            joint = len(best["joint"]) > 1
            status = (("\\textbf{selected}" + (" (joint)" if joint else "")) if r["id"] in best["joint"] else
                      ("eligible" if r["eligible"] else "screened out"))
            L.append("%s %s & %s & %s & %s \\\\" % (r["id"], r["name"], " & ".join(fmt(x) for x in r["g"]),
                                                    "%.3f" % r["S"], status))
        share = 100.0 * counts.get(bid, 0) / n
        others = ", ".join("%s %.1f\\%%" % (k, 100.0 * v / n)
                           for k, v in sorted(counts.items(), key=lambda kv: -kv[1]) if k != bid)
        changed = ["$a_%s%+d \\to$ %s" % (cr[1:], s, b) for cr, s, b in oat if b != bid]
        L.append("\\multicolumn{%d}{@{}p{0.97\\textwidth}}{\\footnotesize Weight sensitivity (10\\,000 Dirichlet samples, $\\kappa=40$): %s kept in %.1f\\%%%s. One-level changes of a single criterion that alter the choice: %s.} \\\\" %
                 (NC, bid, share, (" (others: " + others + ")") if others else "", ", ".join(changed) if changed else "none"))
        L.append("\\midrule")
    return "\n".join(L[:-1])


def robust_table():
    """Rows = checks, columns = case studies."""
    R = []
    for cname, c in CASES.items():
        r = robustness(c["P"], c["w"])
        r["others"] = ", ".join("%s %.0f\\%%" % (k, 100.0 * v / 5000) for k, v in
                                sorted(r["prof_counts"].items(), key=lambda kv: -kv[1])
                                if k not in r["joint"] and v >= 100)
        R.append(r)
    pct = lambda x: "%.1f\\%%" % x
    spec = [
        ("Baseline rules (Eqs.~\\eqref{eq:compat}--\\eqref{eq:suitability_score}, $\\varepsilon=0.05$)", lambda r: r["base"]),
        ("Softer compatibility, one-level shortfall $\\to 2/3$", lambda r: r["soft"]),
        ("Quadratic compatibility, one-level shortfall $\\to 3/4$", lambda r: r["quadratic"]),
        ("Stricter compatibility, one-level shortfall $\\to 1/4$", lambda r: r["strict"]),
        ("TOPSIS aggregation instead of weighted sum", lambda r: r["topsis"]),
        ("No tie tolerance, $\\varepsilon = 0$", lambda r: r["eps0"]),
        ("Wider tie tolerance, $\\varepsilon = 0.10$", lambda r: r["eps10"]),
        ("Weight samples kept, $\\kappa = 10$ (broad)", lambda r: pct(r["k10"])),
        ("Weight samples kept, $\\kappa = 160$ (narrow)", lambda r: pct(r["k160"])),
        ("Perturbed profile tables kept", lambda r: pct(r["prof"]) + ((" {\\scriptsize(%s)}" % r["others"]) if r["others"] else "")),
        ("Criterion C$_8$ removed", lambda r: r["c8off"]),
    ]
    return "\n".join("%s & %s \\\\" % (lab, " & ".join(f(r) for r in R)) for lab, f in spec)


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    for cname, c in CASES.items():
        rows, best = evaluate(c["P"], c["w"])
        print("\n==", cname, "selected:", best["id"], name_of(best["id"]))
        for r in sorted(rows, key=lambda r: -r["S"])[:10]:
            print("  %-4s %-34s S=%.3f elig=%s g=%s" % (r["id"], r["name"][:34], r["S"], r["eligible"], r["g"]))
        bid, counts, oat = sensitivity(c["P"], c["w"])
        print("  sensitivity:", counts, "\n  OAT:", oat)
        rb = robustness(c["P"], c["w"])
        print("  robustness:", rb)
    open("out/master_table.tex", "w", encoding="utf-8").write(master_table())
    open("out/case_table.tex", "w", encoding="utf-8").write(case_table())
    open("out/robust_table.tex", "w", encoding="utf-8").write(robust_table())
    print("\nwrote out/master_table.tex, out/case_table.tex, out/robust_table.tex")
