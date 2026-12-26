"""Simulation: the combined estimate recovers a known effect in Cox models."""
import json, os
import numpy as np
from statsmodels.duration.hazard_regression import PHReg

RNG = np.random.default_rng(19)
N_MAIN, N_SENS = (15000, 25000)


def theta_hat(b_adj1, b_adj2, r):
    return (b_adj1 + r * b_adj2) / (1.0 + r)


def cox_coef(time, event, X):
    mod = PHReg(time, X, status=event)
    try:
        m = mod.fit(disp=0)
    except Exception:
        m = mod.fit(disp=0, method="bfgs")
    return (float(m.params[0]), float(m.bse[0]))


def run(n, tau, s1, s2, b_latent, theta_true, seed):
    rng = np.random.default_rng(seed)
    L = rng.normal(90, tau, n)
    M1 = L + rng.normal(0, s1, n)
    M2 = L + rng.normal(0, s2, n)
    D = M2 - M1
    lp = b_latent * (L - 90) / 10.0 + theta_true * D / 10.0
    t = rng.exponential(np.exp(-lp) * 40.0)
    cens = rng.uniform(0, 60, n)
    time = np.minimum(t, cens)
    event = (t <= cens).astype(int)
    Dz = D / 10.0
    b1, se1 = cox_coef(time, event, np.c_[Dz, M1])
    b2, se2 = cox_coef(time, event, np.c_[Dz, M2])
    bn, _ = cox_coef(time, event, Dz.reshape(-1, 1))
    r = s1**2 / s2**2
    return (b1, b2, theta_hat(b1, b2, r), bn, r)


out = {}
for theta_true in (0.0, -0.25):
    rows = []
    for tau, s1, s2 in (
        (20, 14, 8),
        (20, 8, 14),
        (20, 12, 12),
        (15, 18, 6),
        (30, 10, 5),
        (20, 16, 4),
    ):
        b1, b2, th, bn, r = run(
            N_MAIN,
            tau,
            s1,
            s2,
            b_latent=-0.55,
            theta_true=theta_true,
            seed=int(tau * 100 + s1 * 10 + s2),
        )
        rows.append(
            dict(
                tau=tau,
                s1=s1,
                s2=s2,
                r=round(r, 3),
                naive=round(bn, 4),
                adj_M1=round(b1, 4),
                adj_M2=round(b2, 4),
                theta_hat=round(th, 4),
                truth=theta_true,
                err=round(th - theta_true, 4),
                HR_adj_M1=round(float(np.exp(b1)), 3),
                HR_adj_M2=round(float(np.exp(b2)), 3),
                HR_theta=round(float(np.exp(th)), 3),
            )
        )
    errs = [abs(x["err"]) for x in rows]
    out["truth_0" if theta_true == 0 else "truth_nonzero"] = dict(
        rows=rows, max_err=round(max(errs), 4)
    )
tau, s1, s2 = (20, 14, 8)
b1, b2, _, bn, r_true = run(N_SENS, tau, s1, s2, -0.55, 0.0, seed=99)
sens = []
for r in (0.25, 0.5, 1.0, r_true, 3.0, 5.0, 10.0):
    th = theta_hat(b1, b2, r)
    sens.append(
        dict(r=round(float(r), 3), theta=round(float(th), 4), HR=round(float(np.exp(th)), 3))
    )
out["r_sensitivity"] = sens
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/two_rung_estimator.json", "w"), indent=1)
