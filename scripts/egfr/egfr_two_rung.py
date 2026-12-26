"""eGFR discordance and mortality in NHANES 1999-2004: both adjusted estimates and the combined one."""
import json, os, sys
import numpy as np, pandas as pd
from statsmodels.duration.hazard_regression import PHReg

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


def egfr_cr_cys(scr, scys, age, female):
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.219, -0.144)
    return (
        135
        * np.minimum(scr / k, 1) ** a
        * np.maximum(scr / k, 1) ** (-0.544)
        * np.minimum(scys / 0.8, 1) ** (-0.323)
        * np.maximum(scys / 0.8, 1) ** (-0.778)
        * 0.9961**age
        * np.where(female, 0.963, 1.0)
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
demo = stack(("DEMO.xpt", "DEMO_B.xpt", "DEMO_C.xpt"), ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH1"])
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
d = (
    demo.merge(cr, on="SEQN", how="inner")
    .merge(cys, on="SEQN", how="inner")
    .merge(mort, on="SEQN", how="inner")
)
d = d[(d.eligstat == 1) & d.mortstat.notna() & d.permth_exm.notna()]
d = d.dropna(subset=["SCR", "SSCYST", "RIDAGEYR", "RIAGENDR"])
d = d[(d.RIDAGEYR >= 18) & (d.SCR > 0.1) & (d.SSCYST > 0.1)]
EXTRA = []
try:
    d = d.merge(
        stack(("BMX.xpt", "BMX_B.xpt", "BMX_C.xpt"), ["SEQN", "BMXBMI", "BMXWAIST"]),
        on="SEQN",
        how="left",
    )
    EXTRA += ["BMXBMI", "BMXWAIST"]
    d = d.merge(
        stack(("LAB11.xpt", "L11_B.xpt", "L11_C.xpt"), ["SEQN", "LBXCRP"]), on="SEQN", how="left"
    )
    d["log_crp"] = np.log(d.LBXCRP.clip(lower=0.01))
    EXTRA += ["log_crp"]
    d = d.merge(
        stack(("SMQ.xpt", "SMQ_B.xpt", "SMQ_C.xpt"), ["SEQN", "SMQ020", "SMQ040"]),
        on="SEQN",
        how="left",
    )
    d["ever_smoke"] = (d.SMQ020 == 1).astype(float)
    d["now_smoke"] = d.SMQ040.isin([1, 2]).astype(float)
    EXTRA += ["ever_smoke", "now_smoke"]
    d = d.merge(
        stack(("DIQ.xpt", "DIQ_B.xpt", "DIQ_C.xpt"), ["SEQN", "DIQ010"]), on="SEQN", how="left"
    )
    d["diabetes_dx"] = (d.DIQ010 == 1).astype(float)
    EXTRA += ["diabetes_dx"]
except Exception:
    pass
female = (d.RIAGENDR == 2).to_numpy()
age = d.RIDAGEYR.to_numpy(float)
d["egfr_cr"] = egfr_cr(d.SCR.to_numpy(float), age, female)
d["egfr_cys"] = egfr_cys(d.SSCYST.to_numpy(float), age, female)
d["egfr_both"] = egfr_cr_cys(d.SCR.to_numpy(float), d.SSCYST.to_numpy(float), age, female)
d["disc"] = d.egfr_cys - d.egfr_cr
d["female"] = female.astype(int)
d["age"] = age
d["age2"] = age**2
d["time"] = d.permth_exm.astype(float)
d["event"] = d.mortstat.astype(int)
d = d[d.time > 0]
SD = float(d.disc.std())
d["expo"] = (-(d.disc - d.disc.mean()) / SD).to_numpy(float)
out = {"n": int(len(d)), "deaths": int(d.event.sum()), "disc_sd": round(SD, 3)}


def hr(df, cols):
    mod = PHReg(df["time"].to_numpy(), df[cols].to_numpy(float), status=df["event"].to_numpy())
    try:
        m = mod.fit(disp=0)
    except Exception:
        m = mod.fit(disp=0, method="bfgs")
    return (float(m.params[0]), float(m.bse[0]))


def _resid(cols, y):
    import numpy as _np

    Z = _np.column_stack([_np.asarray(c, float) for c in cols] + [_np.ones(len(y))])
    y = _np.asarray(y, float)
    return y - Z @ _np.linalg.lstsq(Z, y, rcond=None)[0]


_Zd = [d.age, d.age2, d.female]
_cr_r, _cys_r = (_resid(_Zd, d.egfr_cr), _resid(_Zd, d.egfr_cys))
v_cr, v_cys = (float(_cr_r.var(ddof=1)), float(_cys_r.var(ddof=1)))
cov = float(np.cov(_cr_r, _cys_r, ddof=1)[0, 1])
s_cr2, s_cys2 = (v_cr - cov, v_cys - cov)
if s_cr2 > 0 and s_cys2 > 0 and (cov > 0):
    r_hat = s_cr2 / s_cys2
else:
    r_hat = 1.0
out["variance_decomposition"] = dict(
    var_cr=round(v_cr, 2),
    var_cys=round(v_cys, 2),
    cov=round(cov, 2),
    s_cr2=round(s_cr2, 2),
    s_cys2=round(s_cys2, 2),
    r_hat=round(float(r_hat), 3),
    valid=bool(s_cr2 > 0 and s_cys2 > 0 and (cov > 0)),
)


def analyse(label, base, key):
    b_naive, _ = hr(d, ["expo"] + base)
    b_cr, se_cr = hr(d, ["expo"] + base + ["egfr_cr"])
    b_cys, se_cys = hr(d, ["expo"] + base + ["egfr_cys"])
    b_both, _ = hr(d, ["expo"] + base + ["egfr_both"])
    lo_r, hi_r = sorted([b_cr, b_cys])
    sweep = []
    for r in (0.25, 0.5, 1.0, r_hat, 2.0, 4.0, 8.0):
        th = (b_cr + r * b_cys) / (1 + r)
        sweep.append(
            dict(r=round(float(r), 3), theta=round(float(th), 4), HR=round(float(np.exp(th)), 3))
        )
    th_hat = (b_cr + r_hat * b_cys) / (1 + r_hat)
    sh_both = (b_cr - b_both) / b_cr * 100
    sh_theta = (b_cr - th_hat) / b_cr * 100
    float(np.hypot(se_cr / (1 + r_hat), r_hat * se_cys / (1 + r_hat)))
    out[key] = dict(
        naive=round(float(np.exp(b_naive)), 3),
        adj_cr=round(float(np.exp(b_cr)), 3),
        adj_cys=round(float(np.exp(b_cys)), 3),
        adj_both=round(float(np.exp(b_both)), 3),
        bracket=[round(float(np.exp(lo_r)), 3), round(float(np.exp(hi_r)), 3)],
        theta_hat_HR=round(float(np.exp(th_hat)), 3),
        r_hat=round(float(r_hat), 3),
        artefact_share_vs_combined_pct=round(float(sh_both), 1),
        artefact_share_vs_theta_pct=round(float(sh_theta), 1),
        sweep=sweep,
    )


analyse("age and sex", ["age", "age2", "female"], "basic")
if EXTRA:
    cc = d.dropna(subset=EXTRA)
    d_full, d = (d, d.dropna(subset=EXTRA))
    analyse(
        "age, sex, BMI, waist, CRP, smoking, diabetes",
        ["age", "age2", "female"] + EXTRA,
        "with_confounders",
    )
    d = d_full
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/egfr_two_rung.json", "w"), indent=1)
