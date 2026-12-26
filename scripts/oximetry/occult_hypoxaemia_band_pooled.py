"""Pool the within-band occult hypoxaemia odds ratios on the log scale.

The four bands of SaO2 below 88% (70-80, 80-84, 84-86, 86-88%) each give an odds ratio
adjusted for SaO2. Odds ratios are combined on the log scale, so this script pools the
log odds ratios with inverse-variance weights, taking each standard error from the band's
95% interval. It also reports the pair-weighted geometric mean and Cochran's Q with I^2.

Reading: a pooled odds ratio below 1 whose interval excludes 1 means the reversal holds in
the average across bands. A large Q means the bands disagree, so the pooled value summarises
four different estimates and is not a common effect.

Reads results/occult_hypoxaemia_ladder.json (run occult_hypoxaemia_ladder.py first); does
not read BOLD itself. Writes results/occult_hypoxaemia_band_pooled.json.
"""
import json
import math
from pathlib import Path

Z = 1.959964
RES = Path("results")
bands = json.loads((RES / "occult_hypoxaemia_ladder.json").read_text())["within_sao2_bands"]["by_band"]

rows = []
for name, b in bands.items():
    lo, hi = b["ci"]
    se = (math.log(hi) - math.log(lo)) / (2 * Z)
    rows.append({"band": name, "n": b["n"], "OR": b["OR"], "ci": [lo, hi], "logOR": math.log(b["OR"]), "se": se})

w = [1 / r["se"] ** 2 for r in rows]
pooled = sum(wi * r["logOR"] for wi, r in zip(w, rows)) / sum(w)
se_p = 1 / math.sqrt(sum(w))
Q = sum(wi * (r["logOR"] - pooled) ** 2 for wi, r in zip(w, rows))
df = len(rows) - 1
I2 = max(0.0, (Q - df) / Q) if Q > 0 else 0.0
n_tot = sum(r["n"] for r in rows)

out = {
    "pairs": n_tot,
    "inverse_variance_log_pool": {
        "OR": math.exp(pooled),
        "ci": [math.exp(pooled - Z * se_p), math.exp(pooled + Z * se_p)],
    },
    "pair_weighted_geometric_mean_OR": math.exp(sum(r["n"] * r["logOR"] for r in rows) / n_tot),
    "cochran_Q": Q,
    "Q_df": df,
    "I2": I2,
    "bands_below_1": sum(r["OR"] < 1 for r in rows),
    "bands_ci_excluding_1": sum(r["ci"][1] < 1 for r in rows),
    "by_band": rows,
}
RES.mkdir(exist_ok=True)
(RES / "occult_hypoxaemia_band_pooled.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "by_band"}, indent=1))
