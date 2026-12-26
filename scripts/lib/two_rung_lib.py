r"""Shared functions: loaders, Cox model with influence contributions,
error-variance ratios with influence contributions, and the combined estimate.
Imported by gap_and_error_models.py and egfr_lean_mass.py."""

from __future__ import annotations
import os
import numpy as np, pandas as pd
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg

D = "."


def P(f):
    return os.path.join(D, f)


def wald_p(b, se):
    return float(2 * norm.sf(abs(b / se)))


MORT_COLS = [
    ("publicid", 0, 14),
    ("eligstat", 14, 15),
    ("mortstat", 15, 16),
    ("ucod_leading", 16, 19),
    ("diabetes", 19, 20),
    ("hyperten", 20, 21),
    ("dodqtr", 21, 22),
    ("dodyear", 22, 26),
    ("wgt_new", 26, 34),
    ("sa_wgt_new", 34, 42),
    ("permth_int", 42, 45),
    ("permth_exm", 45, 48),
]


def read_xpt(f, cols=None):
    try:
        d = pd.read_sas(P(f), format="xport")
    except Exception:
        import pyreadstat

        d, _ = pyreadstat.read_xport(P(f))
    d.columns = [str(c).upper() for c in d.columns]
    return d[[c for c in cols if c in d.columns]] if cols else d


def stack(files, cols):
    return pd.concat([read_xpt(f, cols) for f in files], ignore_index=True)


def read_mort(f):
    d = pd.read_fwf(
        P(f), colspecs=[(a, b) for _, a, b in MORT_COLS], names=[n for n, _, _ in MORT_COLS]
    )
    d["SEQN"] = pd.to_numeric(d.publicid.astype(str).str[:6], errors="coerce")
    return d[["SEQN", "eligstat", "mortstat", "permth_exm"]]


def egfr_cr(scr, age, female):
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    return (
        142
        * np.minimum(scr / k, 1) ** a
        * np.maximum(scr / k, 1) ** -1.200
        * 0.9938**age
        * np.where(female, 1.012, 1.0)
    )


def egfr_cys(scys, age, female):
    return (
        133
        * np.minimum(scys / 0.8, 1) ** -0.499
        * np.maximum(scys / 0.8, 1) ** -1.328
        * 0.996**age
        * np.where(female, 0.932, 1.0)
    )


# the sandwich machinery
def cox_score_residuals(t, X, ev, beta):
    """Vectorised Lin-Wei-Ying score residuals. They match statsmodels to 1e-15
    (two_rung_variance.py)."""
    order = np.argsort(-t, kind="mergesort")
    Xd, evd = X[order], ev[order]
    w = np.exp(Xd @ beta)
    S0 = np.cumsum(w)
    S1 = np.cumsum(Xd * w[:, None], axis=0)
    xbar = S1 / S0[:, None]
    m = evd == 1
    A = np.cumsum(np.where(m, 1.0 / S0, 0.0)[::-1])[::-1]
    B = np.cumsum(np.where(m[:, None], xbar / S0[:, None], 0.0)[::-1], axis=0)[::-1]
    U = evd[:, None] * (Xd - xbar) - w[:, None] * (Xd * A[:, None] - B)
    out = np.empty_like(U)
    out[order] = U
    return out


def rung(df, cols):
    """Fit one adjusted model; return the exposure coefficient, its influence contributions, and the
    model-based SE for comparison."""
    t = df["time"].to_numpy(float)
    ev = df["event"].to_numpy(float)
    X = df[cols].to_numpy(float)
    mod = PHReg(t, X, status=ev)
    try:
        res = mod.fit(disp=0)
    except Exception:
        res = mod.fit(disp=0, method="bfgs")

    # Newton can overshoot with a spline basis. The score must vanish at the solution; if it does
    # not, refit by BFGS and check again.
    def unsolved(q):
        g = mod.score(np.asarray(q.params)) / np.sqrt(len(df))
        return not np.all(np.isfinite(g)) or np.max(np.abs(g)) > 1e-2

    if unsolved(res):
        res = mod.fit(disp=0, method="bfgs", maxiter=500)
        if unsolved(res):
            raise RuntimeError("Cox fit did not converge: %s" % cols)
    b = np.asarray(res.params)
    V = np.asarray(res.cov_params())
    phi = (cox_score_residuals(t, X, ev, b) @ V.T)[:, 0]
    return float(b[0]), phi, float(np.sqrt(V[0, 0]))


def _resid(cols, y):
    """Residualise y on the model covariates (plus an intercept). The cross-sectional identity must
    be computed on the moments the outcome model conditions on: the rung algebra involves the
    measurements' variances and covariance GIVEN the other covariates, not their raw marginals.
    Raw marginals can give a negative error variance (bp_identity_residualised.py), so every
    ratio is computed on residualised moments."""
    import numpy as _np

    Z = _np.column_stack([_np.asarray(c, float) for c in cols] + [_np.ones(len(y))])
    y = _np.asarray(y, float)
    return y - Z @ _np.linalg.lstsq(Z, y, rcond=None)[0]


def ratio_and_influence(m1, m2):
    """r_hat = s_1^2/s_2^2 from the cross-sectional identity, with its influence contributions."""
    n = len(m1)
    c1 = np.asarray(m1, float) - np.mean(m1)
    c2 = np.asarray(m2, float) - np.mean(m2)
    a = float(c1 @ c1 - c1 @ c2) / (n - 1)
    b = float(c2 @ c2 - c1 @ c2) / (n - 1)
    r = a / b
    u = (c1 * c1 - c1 * c2 - a) / n
    v = (c2 * c2 - c1 * c2 - b) / n
    return r, (u - r * v) / b, a, b


def replicate_ratio(m1, m2, m3):
    """Error variances and r_hat = s_1^2/s_2^2 from three replicate readings.

    Var(M_j - M_k) = s_j^2 + s_k^2 is three equations in three unknowns and needs only that the
    errors are uncorrelated ACROSS readings. It does not need Cov(M_j, M_k) to equal the latent
    variance, which is the assumption that returns a negative variance on this data. Genuine
    within-visit drift in true pressure is absorbed as if it were error, which inflates all three.
    """
    n = len(m1)

    def dv(a, bb):
        d = a - bb
        return float(d.var(ddof=1)), ((d - d.mean()) ** 2 - d.var(ddof=1)) / n

    v12, p12 = dv(m1, m2)
    v13, p13 = dv(m1, m3)
    v23, p23 = dv(m2, m3)
    s1 = (v12 + v13 - v23) / 2
    s2 = (v12 - v13 + v23) / 2
    s3 = (-v12 + v13 + v23) / 2
    ps1 = (p12 + p13 - p23) / 2
    ps2 = (p12 - p13 + p23) / 2
    r = s1 / s2
    return r, (ps1 - r * ps2) / s2, {1: s1, 2: s2, 3: s3}


def combine(b1, phi1, b2, phi2, r, rho):
    th = (b1 + r * b2) / (1 + r)
    w1, w2 = 1.0 / (1 + r), r / (1 + r)
    wr = (b2 - b1) / (1 + r) ** 2
    phi_r = w1 * phi1 + w2 * phi2
    phi = phi_r if rho is None else phi_r + wr * rho
    se = float(np.sqrt(np.sum(phi**2)))
    se_rungs = float(np.sqrt(np.sum(phi_r**2)))
    v1, v2 = float(np.sum(phi1**2)), float(np.sum(phi2**2))
    corr = float(np.sum(phi1 * phi2) / np.sqrt(v1 * v2))
    se_indep = float(np.sqrt(w1**2 * v1 + w2**2 * v2))
    return dict(
        theta=th,
        se=se,
        se_rungs_only=se_rungs,
        se_naive_indep=se_indep,
        corr_rungs=corr,
        var_share_from_r=float(1 - (se_rungs / se) ** 2) if rho is not None else 0.0,
        lo=th - 1.96 * se,
        hi=th + 1.96 * se,
        wr=wr,
    )
