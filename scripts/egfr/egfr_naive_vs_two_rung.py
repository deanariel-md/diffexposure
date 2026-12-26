#!/usr/bin/env python3
r"""Why the unadjusted eGFR hazard ratio sits above the combined estimate.

    python scripts/egfr/egfr_naive_vs_two_rung.py [nhanes_dir]

In a linear model, with r taken from the cross-sectional identity on moments residualised on the
model covariates, the unadjusted coefficient on D equals the combined estimate exactly. In the Cox
model on NHANES the two differ (1.359 against 1.311). Non-collapsibility alone would put the
unadjusted estimate below the combined one, so this script tests which explanation the data support.

  0. Reproduces the real-data numbers: Cox unadjusted, both adjusted estimates, r_hat, combined estimate.
  1. Linear-model check on the same people: outcome = death indicator, same covariates, same r_hat.
     The identity says unadjusted = combined to machine precision.
  2. Non-linearity of mortality in the two eGFRs: likelihood-ratio test of a Cox model linear in
     eGFRcr and eGFRcys against one with a restricted cubic spline (5 knots) in each.
  3. Semi-parametric simulation on the real covariates (outcome simulated). Truth A: log hazard
     linear in both eGFRs, coefficients from the real-data Cox fit. Truth B: log hazard a spline in
     both, coefficients from the real-data spline Cox fit. Exponential baseline calibrated to the
     observed death count; censoring resampled from the observed censored follow-up times within
     survey cycle. For each truth, the mean of (log HR unadjusted - log HR combined) over
     replicates, against the real-data gap.

Aggregate output only. Writes results/egfr_naive_vs_two_rung.json and .log.
"""
from __future__ import annotations
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg

D = sys.argv[1] if len(sys.argv) > 1 else "."
N_REP = 40
SEED = 20261216
LOG = []


def say(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def P(f):
    return os.path.join(D, f)


MORT_COLS = [("publicid", 0, 14), ("eligstat", 14, 15), ("mortstat", 15, 16),
             ("ucod_leading", 16, 19), ("diabetes", 19, 20), ("hyperten", 20, 21),
             ("dodqtr", 21, 22), ("dodyear", 22, 26), ("wgt_new", 26, 34),
             ("sa_wgt_new", 34, 42), ("permth_int", 42, 45), ("permth_exm", 45, 48)]


def read_xpt(f, cols=None):
    try:
        d = pd.read_sas(P(f), format="xport")
    except Exception:
        import pyreadstat
        d, _ = pyreadstat.read_xport(P(f))
    d.columns = [str(c).upper() for c in d.columns]
    return d[[c for c in cols if c in d.columns]] if cols else d


def read_mort(f):
    d = pd.read_fwf(P(f), colspecs=[(a, b) for _, a, b in MORT_COLS],
                    names=[n for n, _, _ in MORT_COLS])
    d["SEQN"] = pd.to_numeric(d.publicid.astype(str).str[:6], errors="coerce")
    return d[["SEQN", "eligstat", "mortstat", "permth_exm"]]


def egfr_cr(scr, age, female):
    k = np.where(female, 0.7, 0.9); a = np.where(female, -0.241, -0.302)
    return (142 * np.minimum(scr / k, 1) ** a * np.maximum(scr / k, 1) ** -1.200
            * 0.9938 ** age * np.where(female, 1.012, 1.0))


def egfr_cys(scys, age, female):
    return (133 * np.minimum(scys / 0.8, 1) ** -0.499 * np.maximum(scys / 0.8, 1) ** -1.328
            * 0.996 ** age * np.where(female, 0.932, 1.0))


# data: same construction as egfr_two_rung.py ----------
cys = read_xpt("SSCARD_A.xpt", ["SEQN", "SSCYST"])
parts = []
for f, var, calib in (("LAB18.xpt", "LBXSCR", True), ("L40_B.xpt", "LBDSCR", False),
                      ("L40_C.xpt", "LBXSCR", False)):
    dd = read_xpt(f, ["SEQN", var])
    if var not in dd.columns:
        var = "LBDSCR" if var == "LBXSCR" else "LBXSCR"
        dd = read_xpt(f, ["SEQN", var])
    dd = dd.rename(columns={var: "SCR"})
    if calib:
        dd["SCR"] = 1.013 * dd["SCR"] + 0.147
    parts.append(dd)
cr = pd.concat(parts, ignore_index=True)
demo = pd.concat([read_xpt(f, ["SEQN", "RIDAGEYR", "RIAGENDR"])
                  for f in ("DEMO.xpt", "DEMO_B.xpt", "DEMO_C.xpt")], ignore_index=True)
mort = pd.concat([read_mort(f) for f in ("NHANES_1999_2000_MORT_2019_PUBLIC.dat",
                                         "NHANES_2001_2002_MORT_2019_PUBLIC.dat",
                                         "NHANES_2003_2004_MORT_2019_PUBLIC.dat")], ignore_index=True)
d = (demo.merge(cr, on="SEQN").merge(cys, on="SEQN").merge(mort, on="SEQN"))
d = d[(d.eligstat == 1) & d.mortstat.notna() & d.permth_exm.notna()]
d = d.dropna(subset=["SCR", "SSCYST", "RIDAGEYR", "RIAGENDR"])
d = d[(d.RIDAGEYR >= 18) & (d.SCR > 0.1) & (d.SSCYST > 0.1)]
female = (d.RIAGENDR == 2).to_numpy(); age = d.RIDAGEYR.to_numpy(float)
d["egfr_cr"] = egfr_cr(d.SCR.to_numpy(float), age, female)
d["egfr_cys"] = egfr_cys(d.SSCYST.to_numpy(float), age, female)
d["disc"] = d.egfr_cys - d.egfr_cr
d["female"] = female.astype(int); d["age"] = age; d["age2"] = age ** 2
d["time"] = d.permth_exm.astype(float); d["event"] = d.mortstat.astype(int)
d = d[d.time > 0].reset_index(drop=True)
SD = float(d.disc.std())
d["expo"] = -(d.disc - d.disc.mean()) / SD
d["cycle"] = np.select([d.SEQN <= 9965, d.SEQN <= 21004], [0, 1], 2)
Z = ["age", "age2", "female"]
out = {"n": int(len(d)), "deaths": int(d.event.sum())}
say(f"n = {len(d):,}  deaths = {int(d.event.sum()):,}")


def resid(y, cols):
    X = np.column_stack([d[c].to_numpy(float) for c in cols] + [np.ones(len(d))])
    y = np.asarray(y, float)
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


cr_r, cys_r = resid(d.egfr_cr, Z), resid(d.egfr_cys, Z)
cv = float(np.cov(cr_r, cys_r, ddof=1)[0, 1])
s1, s2 = float(cr_r.var(ddof=1)) - cv, float(cys_r.var(ddof=1)) - cv
r_hat = s1 / s2
say(f"r_hat residualised on {Z}: {r_hat:.4f}  (s_cr2 {s1:.1f}, s_cys2 {s2:.1f})")
out["r_hat"] = round(r_hat, 4); out["r_residualised_on"] = Z


def cox(time, event, X):
    """Newton from zero; if it overshoots into overflow (non-finite llf, which raises nothing),
    BFGS from zero, then Newton from the BFGS solution to polish it."""
    m = PHReg(time, X, status=event)
    try:
        f = m.fit(disp=0)
        if np.isfinite(f.llf) and np.all(np.isfinite(f.params)):
            return f
    except Exception:
        pass
    fb = m.fit(disp=0, method="bfgs", maxiter=5000)
    try:
        f = m.fit(disp=0, start_params=fb.params)
        if np.isfinite(f.llf) and f.llf >= fb.llf - 1e-6:
            return f
    except Exception:
        pass
    return fb


def ladder(time, event):
    base = d[["expo"] + Z].to_numpy(float)
    b0 = cox(time, event, base).params[0]
    b1 = cox(time, event, np.column_stack([base, d.egfr_cr])).params[0]
    b2 = cox(time, event, np.column_stack([base, d.egfr_cys])).params[0]
    th = (b1 + r_hat * b2) / (1 + r_hat)
    return b0, b1, b2, th


# 0. real data ----------
b0, b1, b2, th = ladder(d.time.to_numpy(), d.event.to_numpy())
real_gap = b0 - th
say(f"\n0. real Cox: unadjusted {np.exp(b0):.3f}, +eGFRcr {np.exp(b1):.3f}, +eGFRcys {np.exp(b2):.3f}, "
    f"two-rung {np.exp(th):.3f}; gap (log) {real_gap:+.4f}")
out["real"] = dict(unadjusted_HR=round(float(np.exp(b0)), 3), rung_cr_HR=round(float(np.exp(b1)), 3),
                   rung_cys_HR=round(float(np.exp(b2)), 3), two_rung_HR=round(float(np.exp(th)), 3),
                   gap_log=round(float(real_gap), 4))

# 1. linear-model identity check ----------
def ols_coef(y, cols):
    X = np.column_stack([d[c].to_numpy(float) for c in cols] + [np.ones(len(d))])
    return float(np.linalg.lstsq(X, y, rcond=None)[0][0])


y = d.event.to_numpy(float)
o0 = ols_coef(y, ["expo"] + Z)
o1 = ols_coef(y, ["expo"] + Z + ["egfr_cr"])
o2 = ols_coef(y, ["expo"] + Z + ["egfr_cys"])
oth = (o1 + r_hat * o2) / (1 + r_hat)
say(f"\n1. linear model, death indicator: unadjusted {o0:.6f}, two-rung {oth:.6f}, "
    f"difference {o0 - oth:.2e}")
out["linear_identity"] = dict(unadjusted=o0, two_rung=oth, abs_diff=abs(o0 - oth),
                              exact=bool(abs(o0 - oth) < 1e-10))

# 2. non-linearity on real data ----------
zc = ((d.egfr_cr - d.egfr_cr.mean()) / d.egfr_cr.std()).to_numpy()
zy = ((d.egfr_cys - d.egfr_cys.mean()) / d.egfr_cys.std()).to_numpy()
ZX = d[Z].to_numpy(float)
ZX = (ZX - ZX.mean(0)) / ZX.std(0)       # scaled so the Cox fit is well conditioned


def orth(A):
    """Orthonormalise centred columns: same column space, well conditioned."""
    return np.linalg.qr(A - A.mean(0))[0] * np.sqrt(len(A))


def rcs(x):
    """Restricted cubic spline, 5 knots at the 5th to 95th percentiles (linear tails, so a few
    extreme eGFR values cannot dominate), as in gap_and_error_models.py."""
    k = np.quantile(x, [.05, .275, .5, .725, .95]); pos = lambda v: np.maximum(v, 0) ** 3
    return np.column_stack([x] + [pos(x - k[j]) - pos(x - k[3]) * (k[4] - k[j]) / (k[4] - k[3])
                                  + pos(x - k[4]) * (k[3] - k[j]) / (k[4] - k[3]) for j in range(3)])


X_lin = np.column_stack([zc, zy, ZX])
Bc, By = orth(rcs(zc)), orth(rcs(zy))
X_cub = np.column_stack([Bc, By, ZX])
f_lin = cox(d.time.to_numpy(), d.event.to_numpy(), X_lin)
f_cub = cox(d.time.to_numpy(), d.event.to_numpy(), X_cub)
lr = 2 * (f_cub.llf - f_lin.llf)
assert np.isfinite(lr), "Cox fit failed"
p_lr = float(stats.chi2.sf(lr, 6))
say(f"\n2. LR test, spline vs linear in both eGFRs: chi2 {lr:.1f} on 6 df, P = {p_lr:.2g}")
out["nonlinearity_LR"] = dict(chi2=round(float(lr), 2), df=6, p=p_lr)

# 3. semi-parametric simulation ----------
rng = np.random.default_rng(SEED)
cens_by_cycle = {c: d.time[(d.event == 0) & (d.cycle == c)].to_numpy() for c in (0, 1, 2)}


def simulate(eta):
    eta = eta - eta.mean()
    n = len(d)
    C = d.time.to_numpy(float).copy()
    dec = d.event.to_numpy() == 1
    for c in (0, 1, 2):
        idx = np.where(dec & (d.cycle.to_numpy() == c))[0]
        C[idx] = rng.choice(cens_by_cycle[c], size=len(idx))
    E = rng.exponential(size=n)
    target = int(d.event.sum())
    lo, hi = -20.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        T = E / np.exp(mid + eta)
        k = int((T <= C).sum())
        lo, hi = (mid, hi) if k < target else (lo, mid)
    T = E / np.exp((lo + hi) / 2 + eta)
    ev = (T <= C).astype(int)
    return np.minimum(T, C), ev


truths = {"A_linear": X_lin @ f_lin.params, "B_spline": X_cub @ f_cub.params}
out["simulation"] = {"n_rep": N_REP, "seed": SEED}
for name, eta in truths.items():
    gaps, rows = [], []
    for i in range(N_REP):
        t, e = simulate(eta)
        s0, s1_, s2_, sth = ladder(t, e)
        gaps.append(s0 - sth); rows.append((s0, s1_, s2_, sth))
    g = np.array(gaps); R = np.array(rows)
    say(f"\n3. truth {name}: mean gap (log) {g.mean():+.4f}  (SD {g.std(ddof=1):.4f}, "
        f"MC SE {g.std(ddof=1)/np.sqrt(len(g)):.4f}); mean HRs unadjusted {np.exp(R[:,0].mean()):.3f}, "
        f"two-rung {np.exp(R[:,3].mean()):.3f}")
    out["simulation"][name] = dict(mean_gap_log=round(float(g.mean()), 4),
                                   sd_gap_log=round(float(g.std(ddof=1)), 4),
                                   mc_se=round(float(g.std(ddof=1) / np.sqrt(len(g))), 4),
                                   mean_unadjusted_HR=round(float(np.exp(R[:, 0].mean())), 3),
                                   mean_two_rung_HR=round(float(np.exp(R[:, 3].mean())), 3))

os.makedirs("results", exist_ok=True)
json.dump(out, open("results/egfr_naive_vs_two_rung.json", "w"), indent=1)
open("results/egfr_naive_vs_two_rung.log", "w", encoding="utf-8").write("\n".join(LOG))
say("wrote results/egfr_naive_vs_two_rung.json")
