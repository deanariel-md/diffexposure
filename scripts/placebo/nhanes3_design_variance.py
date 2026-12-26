"""Blood pressure estimates with variance clustered on the survey design, NHANES III."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "lib"), os.path.join(_HERE, "..", "placebo")]
import nhanes3_placebo as n3

DIR = sys.argv[1] if len(sys.argv) > 1 else "."
ex = n3.load_exam(os.path.join(DIR, "exam.dat"))
design = pd.read_fwf(
    os.path.join(DIR, "exam.dat"),
    colspecs=[(0, 5), (40, 41), (41, 43)],
    names=["SEQN", "SDPPSU6", "SDPSTRA6"],
    dtype=str,
).apply(pd.to_numeric, errors="coerce")
mort = n3.load_mortality(os.path.join(DIR, "NHANES_III_MORT_2019_PUBLIC.dat"))
d = ex.merge(mort, on="SEQN", how="inner").merge(design, on="SEQN", how="left")
d = d[(d.eligstat == 1) & d.mortstat.notna() & (d.HSAGEIR >= 18)]
d = d.dropna(subset=n3.BP_VARS + ["permth_exm"])
d = d[d.permth_exm > 0].reset_index(drop=True)
r1, r2 = (d.PEP6G1.values.astype(float), d.PEP6H1.values.astype(float))
age = d.HSAGEIR.values.astype(float)
male = (d.HSSEX.values == 1).astype(float)
expo = (r2 - r1) / np.std(r2 - r1, ddof=1)
t = np.maximum(d.permth_exm.values / 12.0, 1e-06)
e = d.mortstat.values.astype(float)
cluster = (d.SDPSTRA6.astype(int) * 10 + d.SDPPSU6.astype(int)).to_numpy()
out = {"n": int(len(d)), "deaths": int(e.sum()), "clusters": int(len(np.unique(cluster)))}
for name, held in (("adjusted_reading_1", r1), ("adjusted_reading_2", r2)):
    X = np.column_stack([expo, age, age**2, male, held])
    model = PHReg(t, X, status=e)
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
json.dump(out, open("results/nhanes3_design_variance.json", "w"), indent=1)
