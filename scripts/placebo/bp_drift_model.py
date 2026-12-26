"""The drift model for three blood pressure readings, and the test of equal covariances."""
import json, os

RES = "results"
src = json.load(open(os.path.join(RES, "bp_error_structure.json"), encoding="utf-8"))
dv = src["diff_variances"]
V12, V23, V13 = (float(dv["12"]), float(dv["23"]), float(dv["13"]))
two_s2 = V12 + V23 - V13
s2 = two_s2 / 2.0
v12 = V12 - two_s2
v23 = V23 - two_s2
resid = {"12": two_s2 + v12 - V12, "23": two_s2 + v23 - V23, "13": two_s2 + v12 + v23 - V13}
rep = {"1": (V12 + V13 - V23) / 2, "2": (V12 + V23 - V13) / 2, "3": (V13 + V23 - V12) / 2}
n = int(src["n"])
var = {k: float(v) for k, v in src["variances"].items()}
cov = {k: float(v["cov"]) for k, v in src["pairs"].items()}
contrasts = {
    "cov12_minus_cov23": (cov["12"] - cov["23"], var["2"] * V13 / n),
    "cov12_minus_cov13": (cov["12"] - cov["13"], var["1"] * V23 / n),
    "cov13_minus_cov23": (cov["13"] - cov["23"], var["3"] * V12 / n),
}
cov_test = {
    k: {"difference": round(dv, 2), "se": round(v**0.5, 3), "z": round(dv / v**0.5, 1)}
    for k, (dv, v) in contrasts.items()
}
out = {
    "observed_difference_variances": {"12": V12, "23": V23, "13": V13},
    "replicate_error_variances": {k: round(v, 3) for k, v in rep.items()},
    "replicate_r_23_raw": round(rep["2"] / rep["3"], 3),
    "between_reading_covariances": cov,
    "replicate_model_covariance_test": cov_test,
    "max_abs_z": max((abs(c["z"]) for c in cov_test.values())),
    "common_error_variance_mmHg2": round(s2, 3),
    "latent_step_variance_1_to_2": round(v12, 2),
    "latent_step_variance_2_to_3": round(v23, 2),
    "r_implied": 1.0,
    "max_abs_residual": max((abs(v) for v in resid.values())),
    "residuals": resid,
}
json.dump(out, open(os.path.join(RES, "bp_drift_model.json"), "w", encoding="utf-8"), indent=1)
