"""Bias of the combined estimate in Cox models as the effect of the true quantity grows."""
import json, os, zlib
import numpy as np
from statsmodels.duration.hazard_regression import PHReg

RES = "results"
N, REPS, TAU, S1, S2, THETA = (4000, 200, 15.0, 9.0, 14.0, 0.2)


def implied_b_egfr():
    p = os.path.join(RES, "egfr_two_rung.json")
    if not os.path.exists(p):
        return None
    t = json.load(open(p, encoding="utf-8"))
    v = t["variance_decomposition"]
    tau2, s1, s2 = (v["cov"], v["s_cr2"], v["s_cys2"])
    det = tau2 * s1 + tau2 * s2 + s1 * s2
    lam_sum = tau2 * (s1 + s2) / det
    gap = np.log(t["basic"]["adj_cr"]) - np.log(t["basic"]["adj_cys"])
    b_unit = gap / (lam_sum * t["disc_sd"])
    return float(b_unit * np.sqrt(tau2))


def cox_coef(y, ev, X):
    return float(PHReg(y, X, status=ev).fit(disp=0).params[0])


def one(rng, b_sd):
    alpha = -b_sd / TAU
    L = rng.normal(60, TAU, N)
    m1 = L + rng.normal(0, S1, N)
    m2 = L + rng.normal(0, S2, N)
    d = m2 - m1
    d = (d - d.mean()) / d.std()
    lp = THETA * d + alpha * (L - 60)
    t = rng.exponential(1.0, N) / np.exp(lp) * 40
    cens = rng.uniform(0, 240, N)
    ev = (t <= cens).astype(int)
    y = np.minimum(t, cens)
    b1 = cox_coef(y, ev, np.column_stack([d, m1]))
    b2 = cox_coef(y, ev, np.column_stack([d, m2]))
    c = np.cov(m1, m2)
    r = (c[0, 0] - c[0, 1]) / (c[1, 1] - c[0, 1])
    return ((b1 + r * b2) / (1 + r), b1, b2)


b_egfr = implied_b_egfr()
grid = [0.0, round(b_egfr, 2) if b_egfr else 0.42, 0.8, 1.2, 1.6, 2.0]
rows = []
for b_sd in grid:
    rng = np.random.default_rng(zlib.crc32(("cox_bias_by_b:%g" % b_sd).encode()))
    th = np.array([one(rng, b_sd)[0] for _ in range(REPS)])
    bias = float(th.mean() - THETA)
    mcse = float(th.std(ddof=1) / np.sqrt(REPS))
    rows.append(
        dict(
            b_per_sd_L=b_sd,
            mean_theta=round(float(th.mean()), 4),
            bias=round(bias, 4),
            mc_se=round(mcse, 4),
            relative_bias_pct=round(100 * bias / THETA, 1),
        )
    )
out = dict(
    n=N,
    reps_per_value=REPS,
    true_theta=THETA,
    tau=TAU,
    s1=S1,
    s2=S2,
    implied_b_per_sd_egfr=round(b_egfr, 3) if b_egfr else None,
    sweep=rows,
    max_abs_relative_bias_pct=max((abs(r["relative_bias_pct"]) for r in rows)),
)
os.makedirs(RES, exist_ok=True)
json.dump(out, open(os.path.join(RES, "cox_attenuation.json"), "w", encoding="utf-8"), indent=1)
