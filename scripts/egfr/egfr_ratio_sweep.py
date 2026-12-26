"""The combined eGFR estimate and the share from the choice, across error-variance ratios."""
import json, math, os

RES = "results"
src = json.load(open(os.path.join(RES, "egfr_two_rung.json"), encoding="utf-8"))["basic"]
b1 = math.log(float(src["adj_cr"]))
b2 = math.log(float(src["adj_cys"]))
r_hat = float(src["r_hat"])
GRID = [0.05, 0.25, r_hat, 1.0, 2.0, 4.0]
rows = []
for r in GRID:
    theta = (b1 + r * b2) / (1.0 + r)
    rows.append(
        {
            "r": round(r, 3),
            "theta_logHR": round(theta, 4),
            "theta_HR": round(math.exp(theta), 3),
            "artefact_share_pct": round(100.0 * (1.0 - theta / b1), 1),
        }
    )
out = {
    "rung_1_adj_creatinine_HR": round(math.exp(b1), 3),
    "rung_2_adj_cystatin_HR": round(math.exp(b2), 3),
    "r_hat": r_hat,
    "sweep": rows,
    "artefact_share_unadjusted_pct": round(100.0 * (1.0 - math.log(float(src["naive"])) / b1), 1),
    "share_range_pct": [
        min((x["artefact_share_pct"] for x in rows)),
        max((x["artefact_share_pct"] for x in rows)),
    ],
}
json.dump(out, open(os.path.join(RES, "egfr_ratio_sweep.json"), "w", encoding="utf-8"), indent=1)
