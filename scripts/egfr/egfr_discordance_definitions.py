"""eGFR discordance under the continuous and the two threshold definitions."""
import os, sys, json
import numpy as np, pandas as pd

try:
    from statsmodels.duration.hazard_regression import PHReg
except Exception:
    raise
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


def need(f):
    if not os.path.exists(P(f)):
        return False
    return True


def read_xpt(f, cols=None):
    try:
        d = pd.read_sas(P(f), format="xport")
    except Exception:
        try:
            import pyreadstat

            d, _ = pyreadstat.read_xport(P(f))
        except Exception as e:
            raise SystemExit(f"could not read {f}: {e}")
    d.columns = [str(c).upper() for c in d.columns]
    return d[[c for c in cols if c in d.columns]] if cols else d


def read_mort(f):
    d = pd.read_fwf(
        P(f), colspecs=[(a, b) for _, a, b in MORT_COLS], names=[n for n, _, _ in MORT_COLS]
    )
    d["SEQN"] = pd.to_numeric(d.publicid.astype(str).str[:6], errors="coerce")
    return d[["SEQN", "eligstat", "mortstat", "permth_exm", "ucod_leading"]]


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


req = [
    "SSCARD_A.xpt",
    "LAB18.xpt",
    "L40_B.xpt",
    "L40_C.xpt",
    "DEMO.xpt",
    "DEMO_B.xpt",
    "DEMO_C.xpt",
    "NHANES_1999_2000_MORT_2019_PUBLIC.dat",
    "NHANES_2001_2002_MORT_2019_PUBLIC.dat",
    "NHANES_2003_2004_MORT_2019_PUBLIC.dat",
]
if not all((need(f) for f in req)):
    sys.exit("missing input files")
cys = read_xpt("SSCARD_A.xpt", ["SEQN", "SSCYST", "SSCYSTL", "WTSSCB2Y", "WTSSCB4Y"])
cr_parts = []
for f, var, calib, cyc in (
    ("LAB18.xpt", "LBXSCR", True, "1999-2000"),
    ("L40_B.xpt", "LBDSCR", False, "2001-2002"),
    ("L40_C.xpt", "LBXSCR", False, "2003-2004"),
):
    d = read_xpt(f, ["SEQN", var])
    if var not in d.columns:
        alt = "LBDSCR" if var == "LBXSCR" else "LBXSCR"
        d = read_xpt(f, ["SEQN", alt])
        var = alt
    d = d.rename(columns={var: "SCR"})
    if calib:
        d["SCR"] = 1.013 * d["SCR"] + 0.147
    d["cycle"] = cyc
    cr_parts.append(d)
cr = pd.concat(cr_parts, ignore_index=True)
demo = pd.concat(
    [
        read_xpt(f, ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "SDMVPSU", "SDMVSTRA"])
        for f in ("DEMO.xpt", "DEMO_B.xpt", "DEMO_C.xpt")
    ],
    ignore_index=True,
)
mort = pd.concat([read_mort(f) for f in req[-3:]], ignore_index=True)
d = (
    demo.merge(cr, on="SEQN", how="inner")
    .merge(cys, on="SEQN", how="inner")
    .merge(mort, on="SEQN", how="inner")
)
d = d[(d.eligstat == 1) & d.mortstat.notna() & d.permth_exm.notna()]
d = d.dropna(subset=["SCR", "SSCYST", "RIDAGEYR", "RIAGENDR"])
d = d[(d.RIDAGEYR >= 18) & (d.SCR > 0.1) & (d.SSCYST > 0.1)]
female = (d.RIAGENDR == 2).to_numpy()
age = d.RIDAGEYR.to_numpy(float)
d["egfr_cr"] = egfr_cr(d.SCR.to_numpy(float), age, female)
d["egfr_cys"] = egfr_cys(d.SSCYST.to_numpy(float), age, female)
d["egfr_both"] = egfr_cr_cys(d.SCR.to_numpy(float), d.SSCYST.to_numpy(float), age, female)
d["disc"] = d.egfr_cys - d.egfr_cr
d["female"] = female.astype(int)
d["time"] = d.permth_exm.astype(float)
d["event"] = d.mortstat.astype(int)
d = d[d.time > 0]


def hr(df, cols):
    m = PHReg(df["time"].to_numpy(), df[cols].to_numpy(float), status=df["event"].to_numpy()).fit(
        disp=0
    )
    b, se = (float(m.params[0]), float(m.bse[0]))
    return (
        round(float(np.exp(b)), 3),
        [round(float(np.exp(b - 1.96 * se)), 3), round(float(np.exp(b + 1.96 * se)), 3)],
    )


out = {
    "n": int(len(d)),
    "deaths": int(d.event.sum()),
    "definitions": {},
    "median_follow_up_years": round(float(d.time.median() / 12), 2),
}
for label, expo in (
    ("discordant: eGFRcys - eGFRcr <= -15", (d.disc <= -15).astype(int)),
    (
        "discordant: eGFRcys/eGFRcr <= 0.70",
        (d.egfr_cys / d.egfr_cr <= 0.7).astype(int),
    ),
    (
        "continuous: per -1 SD of discordance",
        -(d.disc - d.disc.mean()) / d.disc.std(),
    ),
):
    dd = d.copy()
    dd["expo"] = expo.to_numpy(float)
    if dd.expo.nunique() > 2 or 200 < dd.expo.sum() < len(dd) - 200:
        rung = {}
        for name, cols in (
            ("age and sex only", ["expo", "RIDAGEYR", "female"]),
            ("+ eGFRcr", ["expo", "RIDAGEYR", "female", "egfr_cr"]),
            ("+ eGFRcys", ["expo", "RIDAGEYR", "female", "egfr_cys"]),
            ("+ eGFRcr-cys", ["expo", "RIDAGEYR", "female", "egfr_both"]),
        ):
            try:
                h, ci = hr(dd, cols)
                rung[name.split("<<")[0].strip()] = dict(HR=h, ci=ci)
            except Exception:
                pass
        out["definitions"][label] = rung
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/egfr_discordance_definitions.json", "w"), indent=1)
