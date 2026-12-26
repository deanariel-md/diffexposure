"""The combined estimate equals regression calibration in linear, logistic and Cox models."""
import json, os, zlib
import numpy as np
from statsmodels.duration.hazard_regression import PHReg

RNG = np.random.default_rng(20260820)
OUT = {}


def gen(n, tau=15.0, s1=9.0, s2=14.0, theta=0.0, alpha=-0.03, rng=None):
    rng = rng or RNG
    L = rng.normal(60, tau, n)
    m1 = L + rng.normal(0, s1, n)
    m2 = L + rng.normal(0, s2, n)
    d = m2 - m1
    lp = theta * (d - d.mean()) / d.std() + alpha * (L - 60)
    t = rng.exponential(1.0, n) / np.exp(lp) * 40
    cens = rng.uniform(0, 240, n)
    ev = (t <= cens).astype(float)
    y = np.minimum(t, cens)
    ybin = (rng.random(n) < 1 / (1 + np.exp(-lp))).astype(float)
    ycon = lp + rng.normal(0, 1.0, n)
    return dict(
        L=L, m1=m1, m2=m2, d=(d - d.mean()) / d.std(), time=y, event=ev, ybin=ybin, ycon=ycon
    )


def cox_b(t, X, ev):
    mod = PHReg(t, np.asarray(X, float), status=ev)
    try:
        res = mod.fit(disp=0)
    except Exception:
        res = mod.fit(disp=0, method="bfgs")
    return float(res.params[0])


def ols_b(X, y):
    X = np.column_stack([np.asarray(X, float), np.ones(len(y))])
    return float(np.linalg.lstsq(X, y, rcond=None)[0][0])


def logit_b(X, y, iters=80):
    X = np.column_stack([np.asarray(X, float), np.ones(len(y))])
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = np.clip(p * (1 - p), 1e-10, None)
        step = np.linalg.solve(X.T * W @ X, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-12:
            break
    return float(b[0])


rows = []
for link in ("linear", "logistic", "cox"):
    for n in (4000, 20000):
        seed = zlib.crc32("{}-{}".format(link, n).encode()) % 2**31
        g = gen(n, rng=np.random.default_rng(seed), theta=0.15)
        m1, m2, d = (g["m1"], g["m2"], g["d"])
        s1_2 = float(m1.var(ddof=1) - np.cov(m1, m2, ddof=1)[0, 1])
        s2_2 = float(m2.var(ddof=1) - np.cov(m1, m2, ddof=1)[0, 1])
        r = s1_2 / s2_2
        lhat = m1 / s1_2 + m2 / s2_2
        if link == "linear":
            b1 = ols_b(np.column_stack([d, m1]), g["ycon"])
            b2 = ols_b(np.column_stack([d, m2]), g["ycon"])
            bc = ols_b(np.column_stack([d, lhat]), g["ycon"])
        elif link == "logistic":
            b1 = logit_b(np.column_stack([d, m1]), g["ybin"])
            b2 = logit_b(np.column_stack([d, m2]), g["ybin"])
            bc = logit_b(np.column_stack([d, lhat]), g["ybin"])
        else:
            b1 = cox_b(g["time"], np.column_stack([d, m1]), g["event"])
            b2 = cox_b(g["time"], np.column_stack([d, m2]), g["event"])
            bc = cox_b(g["time"], np.column_stack([d, lhat]), g["event"])
        th = (b1 + r * b2) / (1 + r)
        rows.append(
            dict(
                link=link,
                n=n,
                rung1=round(b1, 6),
                rung2=round(b2, 6),
                two_rung=round(th, 8),
                calibrated=round(bc, 8),
                abs_diff=float(abs(th - bc)),
                r=round(r, 4),
            )
        )
OUT["exact_identity"] = rows
worst = max((r["abs_diff"] for r in rows))
OUT["max_abs_difference"] = float(worst)
g = gen(20000, rng=np.random.default_rng(99), theta=0.15)
m1, m2, d = (g["m1"], g["m2"], g["d"])
cv = float(np.cov(m1, m2, ddof=1)[0, 1])
s1_2, s2_2 = (float(m1.var(ddof=1) - cv), float(m2.var(ddof=1) - cv))
mu = 0.5 * (m1.mean() + m2.mean())
tsweep = []
for t2 in (10.0, 100.0, cv, 1000.0, 1000000.0):
    w = np.array([1 / s1_2, 1 / s2_2, 1 / t2])
    lh = (m1 * w[0] + m2 * w[1] + mu * w[2]) / w.sum()
    bb = cox_b(g["time"], np.column_stack([d, lh]), g["event"])
    tsweep.append(dict(tau2=round(float(t2), 1), coef=round(bb, 10)))
OUT["tau_sweep"] = tsweep
flex = []
for label, deg in (("linear", 1), ("quadratic", 2), ("cubic", 3), ("quartic", 4)):
    g = gen(30000, rng=np.random.default_rng(2024), theta=0.15)
    m1, m2, d = (g["m1"], g["m2"], g["d"])
    cv = float(np.cov(m1, m2, ddof=1)[0, 1])
    s1_2, s2_2 = (float(m1.var(ddof=1) - cv), float(m2.var(ddof=1) - cv))
    r = s1_2 / s2_2
    lhat = m1 / s1_2 + m2 / s2_2

    def powers(x):
        z = (x - x.mean()) / x.std()
        return [z**k for k in range(1, deg + 1)]

    b1 = cox_b(g["time"], np.column_stack([d] + powers(m1)), g["event"])
    b2 = cox_b(g["time"], np.column_stack([d] + powers(m2)), g["event"])
    bc = cox_b(g["time"], np.column_stack([d] + powers(lhat)), g["event"])
    th = (b1 + r * b2) / (1 + r)
    rel = abs(th - bc) / abs(bc) if bc else float("nan")
    flex.append(
        dict(
            adjustment=label,
            rung1=round(b1, 5),
            rung2=round(b2, 5),
            two_rung=round(th, 5),
            calibrated=round(bc, 5),
            rel_gap=round(float(rel), 5),
            bracketed=bool(min(b1, b2) <= bc <= max(b1, b2)),
        )
    )
OUT["flexible"] = flex
g = gen(20000, rng=np.random.default_rng(7), theta=0.15)
m1, m2, d = (g["m1"], g["m2"], g["d"])
b1 = cox_b(g["time"], np.column_stack([d, m1]), g["event"])
b2 = cox_b(g["time"], np.column_stack([d, m2]), g["event"])
inside = []
for r in (0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0):
    th = (b1 + r * b2) / (1 + r)
    inside.append(bool(min(b1, b2) - 1e-12 <= th <= max(b1, b2) + 1e-12))
OUT["bracket_always_holds"] = bool(all(inside))
OUT["max_abs_difference"] = float(worst)
os.makedirs("results", exist_ok=True)
json.dump(OUT, open("results/two_rung_identity.json", "w"), indent=1)
