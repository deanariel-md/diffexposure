"""The bracket diagnostic for the NHANES III negative control, on the moments the adjusted models use.

    python scripts/placebo/nhanes3_identity_residualised.py <dir with exam.dat and the mortality file>

nhanes3_placebo.py reports the cross-sectional identity on the raw readings (36.44 and 2.42 for
readings 1 and 2). The adjusted models also adjust for age, age squared and sex, so the diagnostic that
matches the algebra of the adjusted models uses the readings after those covariates are regressed out.
bp_identity_residualised.py shows that in NHANES 1999-2004 the raw identity's negative value for
reading 2 (-1.52) becomes +9.88 once the readings are residualised. This script makes the same
check for NHANES III, with the cohort built exactly as in nhanes3_placebo.py (its loaders are
imported, not copied).

Aggregate output only. Writes results/nhanes3_identity_residualised.json."""

import json, os, sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..", "lib"), os.path.join(_HERE, "..", "placebo")]
import nhanes3_placebo as n3

DIR = sys.argv[1] if len(sys.argv) > 1 else "."
ex = n3.load_exam(os.path.join(DIR, "exam.dat"))
mort = n3.load_mortality(os.path.join(DIR, "NHANES_III_MORT_2019_PUBLIC.dat"))
d = ex.merge(mort, on="SEQN", how="inner")
d = d[(d.eligstat == 1) & d.mortstat.notna() & (d.HSAGEIR >= 18)]
d = d.dropna(subset=n3.BP_VARS + ["permth_exm"])
d = d[d.permth_exm > 0].reset_index(drop=True)
r1, r2 = (d.PEP6G1.values.astype(float), d.PEP6H1.values.astype(float))
age = d.HSAGEIR.values.astype(float)
Z = np.column_stack([age, age**2, (d.HSSEX.values == 1).astype(float), np.ones(len(d))])


def resid(y):
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def identity(a, b):
    c = float(np.cov(a, b, ddof=1)[0, 1])
    return (float(np.var(a, ddof=1) - c), float(np.var(b, ddof=1) - c))


raw = identity(r1, r2)
res = identity(resid(r1), resid(r2))
out = {
    "n": int(len(d)),
    "raw": {"s1_2": round(raw[0], 2), "s2_2": round(raw[1], 2)},
    "residualised_on_age_age2_sex": {
        "s1_2": round(res[0], 2),
        "s2_2": round(res[1], 2),
        "r_identity": round(res[0] / res[1], 3),
        "both_nonnegative": bool(min(res) >= 0),
    },
}
print(json.dumps(out, indent=1))
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/nhanes3_identity_residualised.json", "w"), indent=1)
print("wrote results/nhanes3_identity_residualised.json")
