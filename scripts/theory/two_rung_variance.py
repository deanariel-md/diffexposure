"""Simulation: coverage and accuracy of the sandwich variance of the combined estimate."""
import json, os, zlib
import numpy as np
from statsmodels.duration.hazard_regression import PHReg

RNG = np.random.default_rng(20260820)
OUT = {}


def dfbeta_ols(X, y):
    XtXi = np.linalg.inv(X.T @ X)
    e = y - X @ (XtXi @ (X.T @ y))
    return X * e[:, None] @ XtXi.T


def cox_score_residuals(t, X, ev, beta):
    order = np.argsort(-t, kind="mergesort")
    Xd, _td, evd = (X[order], t[order], ev[order])
    w = np.exp(Xd @ beta)
    S0 = np.cumsum(w)
    S1 = np.cumsum(Xd * w[:, None], axis=0)
    xbar = S1 / S0[:, None]
    ev_mask = evd == 1
    inc_a = np.where(ev_mask, 1.0 / S0, 0.0)
    inc_b = np.where(ev_mask[:, None], xbar / S0[:, None], 0.0)
    A = np.cumsum(inc_a[::-1])[::-1]
    B = np.cumsum(inc_b[::-1], axis=0)[::-1]
    U = evd[:, None] * (Xd - xbar) - w[:, None] * (Xd * A[:, None] - B)
    out = np.empty_like(U)
    out[order] = U
    return out


def dfbeta_cox(t, X, ev):
    mod = PHReg(t, X, status=ev)
    try:
        res = mod.fit(disp=0)
    except Exception:
        res = mod.fit(disp=0, method="bfgs")
    b = np.asarray(res.params)
    U = cox_score_residuals(np.asarray(t, float), np.asarray(X, float), np.asarray(ev, float), b)
    return (U @ np.asarray(res.cov_params()).T, b)


def verify_score_residuals(n=600, seed=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    t = rng.exponential(size=n) * np.exp(-0.4 * X[:, 0])
    ev = (rng.random(n) < 0.75).astype(float)
    res = PHReg(t, X, status=ev).fit(disp=0)
    mine = cox_score_residuals(t, X, ev, np.asarray(res.params))
    theirs = np.asarray(res.score_residuals)
    num = float(np.max(np.abs(mine - theirs)))
    den = float(np.max(np.abs(theirs)))
    return (num / den, num)


def ratio_influence(m1, m2):
    n = len(m1)
    c1 = m1 - m1.mean()
    c2 = m2 - m2.mean()
    a = float(c1 @ c1) / (n - 1) - float(c1 @ c2) / (n - 1)
    b = float(c2 @ c2) / (n - 1) - float(c1 @ c2) / (n - 1)
    r = a / b
    u = (c1 * c1 - c1 * c2 - a) / n
    v = (c2 * c2 - c1 * c2 - b) / n
    return (r, (u - r * v) / b, a, b)


def two_rung(phi1, b1, phi2, b2, r, rho):
    th = (b1 + r * b2) / (1 + r)
    w1, w2 = (1.0 / (1 + r), r / (1 + r))
    wr = (b2 - b1) / (1 + r) ** 2
    phi_rungs = w1 * phi1 + w2 * phi2
    phi = phi_rungs + wr * rho
    se = float(np.sqrt(np.sum(phi**2)))
    se_rungs_only = float(np.sqrt(np.sum(phi_rungs**2)))
    v1, v2 = (float(np.sum(phi1**2)), float(np.sum(phi2**2)))
    cov12 = float(np.sum(phi1 * phi2))
    corr = cov12 / np.sqrt(v1 * v2)
    se_indep = float(np.sqrt(w1**2 * v1 + w2**2 * v2))
    return dict(
        theta=float(th),
        se=se,
        se_rungs_only=se_rungs_only,
        se_naive_indep=se_indep,
        corr_rungs=float(corr),
        var_share_from_r=float(1 - (se_rungs_only / se) ** 2),
        se1=float(np.sqrt(v1)),
        se2=float(np.sqrt(v2)),
    )


def gen(n, tau=15.0, s1=9.0, s2=14.0, theta=0.0, alpha=-0.03, cox=True, rng=None):
    rng = rng or RNG
    L = rng.normal(60, tau, n)
    m1 = L + rng.normal(0, s1, n)
    m2 = L + rng.normal(0, s2, n)
    d = m2 - m1
    d = (d - d.mean()) / d.std()
    lp = theta * d + alpha * (L - 60)
    if cox:
        t = rng.exponential(1.0, n) / np.exp(lp) * 40
        cens = rng.uniform(0, 240, n)
        ev = (t <= cens).astype(int)
        y = np.minimum(t, cens)
        return (d, m1, m2, L, y, ev)
    y = lp + rng.normal(0, 1.0, n)
    return (d, m1, m2, L, y, None)


def fit_pair(d, m1, m2, y, ev, cox):
    if cox:
        X1 = np.column_stack([d, m1])
        X2 = np.column_stack([d, m2])
        f1, p1 = dfbeta_cox(y, X1, ev)
        f2, p2 = dfbeta_cox(y, X2, ev)
        return (f1[:, 0], float(p1[0]), f2[:, 0], float(p2[0]))
    X1 = np.column_stack([d, m1, np.ones_like(d)])
    X2 = np.column_stack([d, m2, np.ones_like(d)])
    b1 = np.linalg.lstsq(X1, y, rcond=None)[0]
    b2 = np.linalg.lstsq(X2, y, rcond=None)[0]
    return (dfbeta_ols(X1, y)[:, 0], float(b1[0]), dfbeta_ols(X2, y)[:, 0], float(b2[0]))


def one_rep(n, cox, rng, **kw):
    d, m1, m2, L, y, ev = gen(n, cox=cox, rng=rng, **kw)
    phi1, b1, phi2, b2 = fit_pair(d, m1, m2, y, ev, cox)
    r, rho, a, b = ratio_influence(m1, m2)
    out = two_rung(phi1, b1, phi2, b2, r, rho)
    out["r_hat"] = r
    return out


def study(label, n, reps, cox, truth, **kw):
    rng = np.random.default_rng(zlib.crc32(label.encode()) % 2**31)
    ths, ses, ses_ind, ses_ru, shares, cors, rs = ([], [], [], [], [], [], [])
    cover = 0
    for _ in range(reps):
        o = one_rep(n, cox, rng, theta=truth, **kw)
        ths.append(o["theta"])
        ses.append(o["se"])
        ses_ind.append(o["se_naive_indep"])
        ses_ru.append(o["se_rungs_only"])
        shares.append(o["var_share_from_r"])
        cors.append(o["corr_rungs"])
        rs.append(o["r_hat"])
        cover += abs(o["theta"] - truth) <= 1.96 * o["se"]
    emp = float(np.std(ths, ddof=1))
    res = dict(
        n=n,
        reps=reps,
        true_theta=truth,
        mean_theta=float(np.mean(ths)),
        bias=float(np.mean(ths) - truth),
        empirical_sd=emp,
        mean_analytic_se=float(np.mean(ses)),
        ratio_analytic_to_empirical=float(np.mean(ses) / emp),
        mean_se_ignoring_r=float(np.mean(ses_ru)),
        mean_se_ignoring_corr_and_r=float(np.mean(ses_ind)),
        coverage_95=cover / reps,
        mean_rung_corr=float(np.mean(cors)),
        mean_var_share_from_r=float(np.mean(shares)),
        mean_r_hat=float(np.mean(rs)),
    )
    return res


rel_dev, abs_dev = verify_score_residuals()
OUT["score_residual_check"] = dict(max_rel_dev=float(rel_dev), max_abs_dev=float(abs_dev))
OUT["linear_null"] = study("linear, true null", 4000, 20000, False, 0.0)
OUT["linear_effect"] = study("linear, true effect", 4000, 20000, False, 0.15)
OUT["cox_null"] = study("Cox, true null", 4000, 800, True, 0.0)
OUT["cox_effect"] = study("Cox, true effect", 4000, 800, True, 0.2)
sweep = []
for s2 in (9.0, 12.0, 16.0, 22.0, 30.0):
    rng = np.random.default_rng(7 + int(s2))
    reps = 250
    acc = [one_rep(3000, False, rng, s1=9.0, s2=s2, theta=0.0) for _ in range(reps)]
    ths = [a["theta"] for a in acc]
    row = dict(
        s1=9.0,
        s2=s2,
        r_hat=float(np.mean([a["r_hat"] for a in acc])),
        empirical_sd=float(np.std(ths, ddof=1)),
        mean_analytic_se=float(np.mean([a["se"] for a in acc])),
        var_share_from_r=float(np.mean([a["var_share_from_r"] for a in acc])),
        corr_rungs=float(np.mean([a["corr_rungs"] for a in acc])),
    )
    row["ratio"] = row["mean_analytic_se"] / row["empirical_sd"]
    sweep.append(row)
OUT["r_term_sweep"] = sweep
shares = [100 * r["var_share_from_r"] for r in sweep]
KEYS = ("linear_null", "linear_effect", "cox_null", "cox_effect")
zs = []
for k in KEYS:
    R = OUT[k]["reps"]
    ratio = OUT[k]["ratio_analytic_to_empirical"]
    mcse = ratio / np.sqrt(2 * (R - 1))
    z = (ratio - 1) / mcse
    zs.append(float(z))
    OUT[k]["mc_se_of_ratio"] = round(float(mcse), 4)
    OUT[k]["z_ratio_vs_one"] = round(float(z), 2)
tot_reps = sum((OUT[k]["reps"] for k in KEYS))
pooled_cov = sum((OUT[k]["coverage_95"] * OUT[k]["reps"] for k in KEYS)) / tot_reps
cov_se = float(np.sqrt(pooled_cov * (1 - pooled_cov) / tot_reps))
from math import erf, sqrt as _sqrt


def _Phi(x):
    return 0.5 * (1 + erf(x / _sqrt(2)))


for k in KEYS:
    bs = OUT[k]["bias"] / OUT[k]["empirical_sd"]
    pred = _Phi(1.96 - bs) + _Phi(1.96 + bs) - 1
    OUT[k]["coverage_predicted_from_bias"] = round(float(pred), 4)
    OUT[k]["coverage_unexplained"] = round(float(OUT[k]["coverage_95"] - pred), 4)
worst = max((abs(OUT[k]["ratio_analytic_to_empirical"] - 1) for k in KEYS))
cov_min = min((OUT[k]["coverage_95"] for k in KEYS))
worst_z = max((abs(z) for z in zs))
OUT["summary"] = dict(
    worst_se_ratio_error=round(float(worst), 4),
    worst_z=round(float(worst_z), 2),
    min_coverage=float(cov_min),
    pooled_coverage=round(float(pooled_cov), 4),
    pooled_coverage_ci=[
        round(float(pooled_cov - 1.96 * cov_se), 4),
        round(float(pooled_cov + 1.96 * cov_se), 4),
    ],
    total_replicates=int(tot_reps),
)
os.makedirs("results", exist_ok=True)
json.dump(OUT, open("results/two_rung_variance.json", "w"), indent=1)
