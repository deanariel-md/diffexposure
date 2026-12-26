"""eGFR discordance with lean mass from dual-energy x-ray absorptiometry added.

The error-variance ratio is the cross-sectional ratio of the full cohort, given age and sex, and it is
held at that value in every model, so that adding covariates does not change the weights."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "lib"), os.path.join(_HERE, "..", "placebo")]
import two_rung_lib as trl

D = sys.argv[1] if len(sys.argv) > 1 else "."


def P(f):
    return os.path.join(D, f)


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
        * np.maximum(scr / k, 1) ** (-1.2)
        * 0.9938**age
        * np.where(female, 1.012, 1.0)
    )


def egfr_cys(scys, age, female):
    return (
        133
        * np.minimum(scys / 0.8, 1) ** (-0.499)
        * np.maximum(scys / 0.8, 1) ** (-1.328)
        * 0.996**age
        * np.where(female, 0.932, 1.0)
    )


def cox(df, cols):
    mod = PHReg(
        df["time"].to_numpy(float), df[cols].to_numpy(float), status=df["event"].to_numpy(float)
    )
    try:
        res = mod.fit(disp=0)
    except Exception:
        res = mod.fit(disp=0, method="bfgs")
    V = np.asarray(res.cov_params())
    return (float(res.params[0]), float(np.sqrt(V[0, 0])))


def rubin(ests, ses):
    m = len(ests)
    qbar = float(np.mean(ests))
    ubar = float(np.mean(np.square(ses)))
    b = float(np.var(ests, ddof=1)) if m > 1 else 0.0
    total = ubar + (1 + 1.0 / m) * b
    return (qbar, float(np.sqrt(total)))


demo = stack(("DEMO.xpt", "DEMO_B.xpt", "DEMO_C.xpt"), ["SEQN", "RIDAGEYR", "RIAGENDR"])
mort = pd.concat(
    [
        read_mort(f)
        for f in (
            "NHANES_1999_2000_MORT_2019_PUBLIC.dat",
            "NHANES_2001_2002_MORT_2019_PUBLIC.dat",
            "NHANES_2003_2004_MORT_2019_PUBLIC.dat",
        )
    ],
    ignore_index=True,
)
cys = read_xpt("SSCARD_A.xpt", ["SEQN", "SSCYST"])
cr_parts = []
for f, var, calib in (
    ("LAB18.xpt", "LBXSCR", True),
    ("L40_B.xpt", "LBDSCR", False),
    ("L40_C.xpt", "LBXSCR", False),
):
    dd = read_xpt(f, ["SEQN", var])
    if var not in dd.columns:
        var = "LBDSCR" if var == "LBXSCR" else "LBXSCR"
        dd = read_xpt(f, ["SEQN", var])
    dd = dd.rename(columns={var: "SCR"})
    if calib:
        dd["SCR"] = 1.013 * dd["SCR"] + 0.147
    cr_parts.append(dd)
cr = pd.concat(cr_parts, ignore_index=True)
g = (
    demo.merge(cr, on="SEQN", how="inner")
    .merge(cys, on="SEQN", how="inner")
    .merge(mort, on="SEQN", how="inner")
)
g = g[(g.eligstat == 1) & g.mortstat.notna() & g.permth_exm.notna()]
g = g.dropna(subset=["SCR", "SSCYST", "RIDAGEYR", "RIAGENDR"])
g = g[(g.RIDAGEYR >= 18) & (g.SCR > 0.1) & (g.SSCYST > 0.1)]
bmx = stack(("BMX.xpt", "BMX_B.xpt", "BMX_C.xpt"), ["SEQN", "BMXBMI", "BMXWAIST", "BMXHT"])
g = g.merge(bmx, on="SEQN", how="left")
crp = stack(("LAB11.xpt", "L11_B.xpt", "L11_C.xpt"), ["SEQN", "LBXCRP"])
g = g.merge(crp, on="SEQN", how="left")
g["log_crp"] = np.log(g.LBXCRP.clip(lower=0.01))
smq = stack(("SMQ.xpt", "SMQ_B.xpt", "SMQ_C.xpt"), ["SEQN", "SMQ020", "SMQ040"])
g = g.merge(smq, on="SEQN", how="left")
g["ever_smoke"] = (g.SMQ020 == 1).astype(float)
g["now_smoke"] = g.SMQ040.isin([1, 2]).astype(float)
diq = stack(("DIQ.xpt", "DIQ_B.xpt", "DIQ_C.xpt"), ["SEQN", "DIQ010"])
g = g.merge(diq, on="SEQN", how="left")
g["diabetes_dx"] = (g.DIQ010 == 1).astype(float)
fem = (g.RIAGENDR == 2).to_numpy()
ag = g.RIDAGEYR.to_numpy(float)
g["egfr_cr"] = egfr_cr(g.SCR.to_numpy(float), ag, fem)
g["egfr_cys"] = egfr_cys(g.SSCYST.to_numpy(float), ag, fem)
g["age"] = ag
g["age2"] = ag**2
g["female"] = fem.astype(float)
g["time"] = g.permth_exm.astype(float)
g["event"] = g.mortstat.astype(int)
g = g[g.time > 0].reset_index(drop=True)
dxa = pd.concat(
    [
        read_xpt(f, ["SEQN", "DXDTOLI", "DXDTOFAT", "DXAEXSTS"])
        for f in ("DXX.xpt", "DXX_B.xpt", "DXX_C.xpt")
    ],
    ignore_index=True,
)
dxa = dxa[dxa.DXAEXSTS == 1].dropna(subset=["DXDTOLI", "DXDTOFAT"])
dxa["imp"] = dxa.groupby("SEQN").cumcount()
n_imp = int(dxa.imp.max()) + 1
CONF = ["BMXBMI", "BMXWAIST", "log_crp", "ever_smoke", "now_smoke", "diabetes_dx"]
BASE = ["age", "age2", "female"]


def _resid(cols, y):
    import numpy as _np

    Z = _np.column_stack([_np.asarray(c, float) for c in cols] + [_np.ones(len(y))])
    y = _np.asarray(y, float)
    return y - Z @ _np.linalg.lstsq(Z, y, rcond=None)[0]


have = set(dxa.SEQN.unique())
cc = g.dropna(subset=CONF).copy()
sub = cc[cc.SEQN.isin(have) & cc.BMXHT.notna()].copy()
disc = sub.egfr_cys - sub.egfr_cr
sub["expo"] = (-(disc - disc.mean()) / disc.std()).to_numpy(float)
_Zs = [g[k] for k in BASE]
_crs, _cyss = (_resid(_Zs, g.egfr_cr), _resid(_Zs, g.egfr_cys))
v_cr, v_cys = (float(_crs.var(ddof=1)), float(_cyss.var(ddof=1)))
cov = float(np.cov(_crs, _cyss, ddof=1)[0, 1])
r_hat = (v_cr - cov) / (v_cys - cov)
out = dict(
    n_full=int(len(cc)),
    n_dxa=int(len(sub)),
    deaths_dxa=int(sub.event.sum()),
    n_imputations=n_imp,
    r_hat=round(float(r_hat), 3),
    mean_age_dxa=round(float(sub.age.mean()), 1),
    mean_age_full=round(float(cc.age.mean()), 1),
)


def ladder(extra, label, conf=None):
    conf = CONF if conf is None else conf
    res = {}
    for rung, proxy in (("adj_cr", "egfr_cr"), ("adj_cys", "egfr_cys")):
        ests, ses = ([], [])
        for i in range(n_imp):
            di = dxa[dxa.imp == i][["SEQN", "DXDTOLI", "DXDTOFAT"]]
            m = sub.merge(di, on="SEQN", how="inner")
            if m.empty:
                continue
            ht = m.BMXHT.to_numpy(float) / 100.0
            m["lean_idx"] = m.DXDTOLI.to_numpy(float) / 1000.0 / ht**2
            m["fat_idx"] = m.DXDTOFAT.to_numpy(float) / 1000.0 / ht**2
            m["height"] = ht
            cols = ["expo"] + BASE + conf + extra + [proxy]
            b, se = cox(m, cols)
            ests.append(b)
            ses.append(se)
        q, s = rubin(ests, ses)
        res[rung] = (q, s)
    b1, s1 = res["adj_cr"]
    b2, s2 = res["adj_cys"]
    th = (b1 + r_hat * b2) / (1 + r_hat)
    return dict(
        label=label,
        adj_cr_HR=round(float(np.exp(b1)), 3),
        adj_cys_HR=round(float(np.exp(b2)), 3),
        two_rung_HR=round(float(np.exp(th)), 3),
        two_rung_log=round(float(th), 5),
        bracket=[
            round(float(min(np.exp(b1), np.exp(b2))), 3),
            round(float(max(np.exp(b1), np.exp(b2))), 3),
        ],
        adj_cr_p=round(float(2 * norm.sf(abs(b1 / s1))), 4),
    )


_prem = []
for i in range(n_imp):
    di = dxa[dxa.imp == i][["SEQN", "DXDTOLI", "DXDTOFAT"]]
    m = sub.merge(di, on="SEQN", how="inner")
    ht = m.BMXHT.to_numpy(float) / 100.0
    li = m.DXDTOLI.to_numpy(float) / 1000.0 / ht**2
    _prem.append(float(np.corrcoef(m.expo.to_numpy(float), li)[0, 1]))
out["corr_exposure_leanindex"] = round(float(np.mean(_prem)), 4)
OTHER = ["log_crp", "ever_smoke", "now_smoke", "diabetes_dx"]
rows = [
    ladder([], "BMI, waist, CRP, smoking, diabetes"),
    ladder(["height"], "+ height"),
    ladder(["fat_idx"], "+ DXA fat mass index"),
    ladder(["lean_idx"], "+ DXA lean mass index"),
    ladder(["lean_idx", "fat_idx"], "+ DXA lean and fat mass index"),
    ladder(["lean_idx", "fat_idx"], "DXA lean and fat replacing BMI and waist", conf=OTHER),
]
out["ladder"] = rows
base = rows[0]["two_rung_log"]
for r in rows:
    share = 100 * (base - r["two_rung_log"]) / base if base else float("nan")
    r["pct_of_surviving_removed"] = round(float(share), 1)
lean = [r for r in rows if r["label"] == "+ DXA lean mass index"][0]
ctrl = [r for r in rows if r["label"].startswith("+ height")][0]
out["lean_removes_pct"] = lean["pct_of_surviving_removed"]
out["height_control_removes_pct"] = ctrl["pct_of_surviving_removed"]
out["net_of_control"] = round(
    float(lean["pct_of_surviving_removed"] - ctrl["pct_of_surviving_removed"]), 1
)
# Interval for the change the lean mass index makes to the combined log hazard ratio. The same
# people are in both models, so the interval uses the difference of the influence contributions,
# combined over the imputations by Rubin's rules.
_q, _v, _two = ([], [], [])
for i in range(n_imp):
    m = sub.merge(dxa[dxa.imp == i][["SEQN", "DXDTOLI"]], on="SEQN", how="inner")
    m["lean_idx"] = (m.DXDTOLI.to_numpy(float) / 1000.0) / (m.BMXHT.to_numpy(float) / 100.0) ** 2
    pair = []
    for extra in ([], ["lean_idx"]):
        cv = BASE + CONF + extra
        b1, p1, _ = trl.rung(m, ["expo"] + cv + ["egfr_cr"])
        b2, p2, _ = trl.rung(m, ["expo"] + cv + ["egfr_cys"])
        pair.append(((b1 + r_hat * b2) / (1 + r_hat), (p1 + r_hat * p2) / (1 + r_hat)))
    _q.append(pair[1][0] - pair[0][0])
    _v.append(float(np.sum((pair[1][1] - pair[0][1]) ** 2)))
    _two.append((pair[1][0], float(np.sum(pair[1][1] ** 2))))


def _pool(q, v):
    q, v = (np.asarray(q), np.asarray(v))
    return (float(q.mean()), float(np.sqrt(v.mean() + (1 + 1 / len(q)) * q.var(ddof=1))))


_d, _s = _pool(_q, _v)
_t, _ts = _pool([a for a, _ in _two], [b for _, b in _two])
out["lean_change"] = dict(
    ratio_of_HRs=round(float(np.exp(_d)), 4),
    ci=[round(float(np.exp(_d - 1.96 * _s)), 4), round(float(np.exp(_d + 1.96 * _s)), 4)],
    two_rung_with_lean_HR=round(float(np.exp(_t)), 4),
    two_rung_with_lean_ci=[
        round(float(np.exp(_t - 1.96 * _ts)), 4),
        round(float(np.exp(_t + 1.96 * _ts)), 4),
    ],
)
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/egfr_lean_mass.json", "w"), indent=1)
