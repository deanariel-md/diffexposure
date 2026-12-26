"""Correlated measurement errors and the combined estimate.

With Cov(e1, e2) = omega the induced coefficients become
lambda_1 = tau^2 (s1^2 - omega)/det' and lambda_2 = tau^2 (s2^2 - omega)/det'. Both CKD-EPI 2021
equations contain the same age and sex terms, so omega is not zero by construction, and the
cross-sectional identity is biased for each error variance.

lambda_1/lambda_2 = (s1^2 - omega)/(s2^2 - omega), and the identity returns
s_hat_j^2 = Var(M_j) - Cov(M1, M2) = s_j^2 - omega. The identity is biased for each error variance
separately and exact for their ratio, which is the only quantity the combined estimate uses.

Writes results/omega_sensitivity.json."""

import os
import json, numpy as np, sympy as sp

out = {}
tau2, s1, s2, w = sp.symbols("tau2 s1 s2 omega", positive=True)
S1 = sp.Matrix([[s1 + s2 - 2 * w, w - s1], [w - s1, tau2 + s1]])
c1 = sp.Matrix([[0], [tau2]])
S2 = sp.Matrix([[s1 + s2 - 2 * w, s2 - w], [s2 - w, tau2 + s2]])
c2 = sp.Matrix([[0], [tau2]])
lam1 = sp.simplify((S1.inv() * c1)[0])
lam2 = sp.simplify(-(S2.inv() * c2)[0])
ratio = sp.simplify(lam1 / lam2)
identity_ratio = sp.simplify((s1 - w) / (s2 - w))
out["lambda1"] = str(lam1)
out["lambda2"] = str(lam2)
out["ratio_lambda1_over_lambda2"] = str(ratio)
out["ratio_equals_identity_ratio"] = bool(sp.simplify(ratio - identity_ratio) == 0)
print("lambda1/lambda2 =", ratio)
print("identity ratio  =", identity_ratio)
print("EXACTLY EQUAL:", out["ratio_equals_identity_ratio"])
rows = []
rng = np.random.default_rng(20260821)
for _ in range(400):
    t2 = rng.uniform(50, 600)
    a = rng.uniform(20, 300)
    b = rng.uniform(20, 300)
    om = rng.uniform(0, 0.95 * min(a, b))
    f = sp.lambdify((tau2, s1, s2, w), (lam1, lam2), "numpy")
    l1, l2 = f(t2, a, b, om)
    rows.append((l1 / l2, (a - om) / (b - om)))
rows = np.array(rows)
out["grid_max_abs_diff"] = float(np.max(np.abs(rows[:, 0] - rows[:, 1])))
out["grid_n"] = len(rows)
print(
    "grid max |lambda-ratio - identity-ratio| over %d settings: %.3e"
    % (len(rows), out["grid_max_abs_diff"])
)
var_cr, var_cys, cov = (255.07, 277.8, 132.05)
sh_cr, sh_cys = (var_cr - cov, var_cys - cov)
r_hat = sh_cr / sh_cys
b1, b2 = (np.log(1.495), np.log(1.123))
theta = (b1 + r_hat * b2) / (1 + r_hat)
out["egfr"] = {
    "s_hat_cr": round(sh_cr, 2),
    "s_hat_cys": round(sh_cys, 2),
    "r_hat": round(r_hat, 4),
    "theta_HR": round(float(np.exp(theta)), 4),
}
sweep = []
for om in [0, 30, 60, 90, 123.0]:
    s_cr_true, s_cys_true = (sh_cr + om, sh_cys + om)
    r_om = (s_cr_true - om) / (s_cys_true - om)
    th = (b1 + r_om * b2) / (1 + r_om)
    sweep.append(
        {
            "omega": om,
            "implied_s_cr2": round(s_cr_true, 2),
            "implied_s_cys2": round(s_cys_true, 2),
            "r": round(r_om, 4),
            "theta_HR": round(float(np.exp(th)), 4),
        }
    )
out["egfr"]["omega_sweep"] = sweep
print("\nomega sweep on the eGFR cohort (identity output held fixed):")
for s in sweep:
    print(
        "  omega=%5.1f  s_cr^2=%6.2f  s_cys^2=%6.2f  r=%.4f  theta HR=%.4f"
        % (s["omega"], s["implied_s_cr2"], s["implied_s_cys2"], s["r"], s["theta_HR"])
    )
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/omega_sensitivity.json", "w"), indent=1)
print("\nwrote results/omega_sensitivity.json")
