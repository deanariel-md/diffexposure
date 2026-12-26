"""Blood pressure estimates with variance clustered on the survey design, NHANES 1999-2004."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg

D = sys.argv[1] if len(sys.argv) > 1 else "."
MORT_COLS = [
    ("publicid", 0, 14),
    ("eligstat", 14, 15),
    ("mortstat", 15, 16),
    ("permth_exm", 45, 48),
]


def P(f):
    return os.path.join(D, f)


def read_xpt(f, cols):
    d = pd.read_sas(P(f), format="xport")
    d.columns = [str(c).upper() for c in d.columns]
    return d[[c for c in cols if c in d.columns]]


def read_mort(f):
    d = pd.read_fwf(
        P(f), colspecs=[(a, b) for _, a, b in MORT_COLS], names=[n for n, _, _ in MORT_COLS]
    )
    d["SEQN"] = pd.to_numeric(d.publicid.astype(str).str[:6], errors="coerce")
    return d[["SEQN", "eligstat", "mortstat", "permth_exm"]]


demo = pd.concat(
    [
        read_xpt(f, ["SEQN", "RIDAGEYR", "RIAGENDR", "SDMVPSU", "SDMVSTRA"])
        for f in ("DEMO.xpt", "DEMO_B.xpt", "DEMO_C.xpt")
    ],
    ignore_index=True,
)
bp = pd.concat(
    [
        read_xpt(f, ["SEQN", "BPXSY1", "BPXSY2", "BPXSY3"])
        for f in ("BPX.xpt", "BPX_B.xpt", "BPX_C.xpt")
    ],
    ignore_index=True,
)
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
b = demo.merge(bp, on="SEQN", how="inner").merge(mort, on="SEQN", how="inner")
b = b[(b.eligstat == 1) & b.mortstat.notna() & b.permth_exm.notna()]
b = b.dropna(subset=["BPXSY1", "BPXSY2", "BPXSY3", "RIDAGEYR", "RIAGENDR"])
b = b[(b.RIDAGEYR >= 18) & (b.BPXSY1 > 50) & (b.BPXSY2 > 50) & (b.BPXSY3 > 50)]
b["time"] = b.permth_exm.astype(float)
b["event"] = b.mortstat.astype(int)
b = b[b.time > 0].reset_index(drop=True)
age = b.RIDAGEYR.to_numpy(float)
female = (b.RIAGENDR == 2).to_numpy(float)
expo = ((b.BPXSY2 - b.BPXSY1) / (b.BPXSY2 - b.BPXSY1).std()).to_numpy(float)
cluster = (b.SDMVSTRA.astype(int) * 10 + b.SDMVPSU.astype(int)).to_numpy()
out = {"n": int(len(b)), "deaths": int(b.event.sum()), "clusters": int(len(np.unique(cluster)))}
for name, col in (("adjusted_reading_1", b.BPXSY1), ("adjusted_reading_2", b.BPXSY2)):
    z = ((col - col.mean()) / col.std()).to_numpy(float)
    X = np.column_stack([expo, age, age**2, female, z, z**2, z**3])
    model = PHReg(b.time.to_numpy(float), X, status=b.event.to_numpy(float))
    res = {}
    for label, kw in (("model_based", {}), ("design_clustered", {"groups": cluster})):
        f = model.fit(disp=0, **kw)
        beta, se = float(f.params[0]), float(np.sqrt(f.cov_params()[0, 0]))
        res[label] = {
            "HR": float(np.exp(beta)),
            "ci": [float(np.exp(beta - 1.96 * se)), float(np.exp(beta + 1.96 * se))],
            "P": float(2 * norm.sf(abs(beta / se))),
        }
    out[name] = res
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/bp_placebo_design_variance.json", "w"), indent=1)
