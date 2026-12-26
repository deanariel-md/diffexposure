"""The coefficient that adjusting for measurement 1 gives an exposure with no effect.

    python scripts/theory/induced_coefficient.py

With error variances s1, s2 and true-value variance t, lambda1 = t*s1 / (t*s1 + t*s2 + s1*s2).
Dividing by t**2 gives a / (a + b + a*b) with a = s1/t and b = s2/t, so the surface depends on the
two error variances relative to the variance of the true quantity and on nothing else.

Reads results/gap_and_error_models.json (run gap_and_error_models.py first) for the three examples
and for the replicate-based values in the two blood-pressure surveys.
Writes results/induced_coefficient.json (a, b, lambda1 and lambda2 for each example, and for each
survey on raw and covariate-adjusted readings under `replicate_examples`) and
results/induced_coefficient_grid.csv (the surface; rows b, columns a).

The script checks the closed form against the least-squares coefficient computed from the covariance
matrix of D and M1, and that lambda1/lambda2 equals a/b.
"""

import json, os
import numpy as np


def lam(a, b):
    return a / (a + b + a * b)


def from_covariances(a, b):
    """Coefficient of D in the regression of L on D = M2 - M1 and M1, with Var(L) = 1."""
    V = np.array([[a + b, -a], [-a, 1 + a]])
    return np.linalg.solve(V, np.array([0.0, 1.0]))[0]


grid = np.geomspace(0.02, 2.0, 121)
Z = lam(grid[None, :], grid[:, None])  # columns: measurement 1, rows: measurement 2
check = max(
    abs(Z[j, i] - from_covariances(grid[i], grid[j]))
    for i in range(0, 121, 10)
    for j in range(0, 121, 10)
)
assert check < 1e-12, check

diag = json.load(open("results/gap_and_error_models.json"))["diagnostic"]
examples = {}
for k in ("nhanes3", "nhanes9904", "egfr"):
    t = diag[k]["tau_sq"]
    a = diag[k]["s1_sq"]["est"] / t
    b = diag[k]["s2_sq"]["est"] / t
    assert abs(lam(a, b) / lam(b, a) - a / b) < 1e-9
    examples[k] = dict(tau_sq=t, a=a, b=b, lambda1=lam(a, b), lambda2=lam(b, a))

# The same quantities from the three-reading replicate structure, for the two blood-pressure surveys,
# on the raw readings and on readings given the covariates: the error variance of reading 2 is the
# common error variance, reading 1 adds the step between readings 1 and 2, and the latent variance is
# the variance of reading 2 less its error variance.
gap = json.load(open("results/gap_and_error_models.json"))
replicate = {}
for k in ("nhanes3", "nhanes9904"):
    replicate[k] = {}
    for frame, rkey in (("raw", "r_replicate"), ("given_covariates", "r_replicate_given_covariates")):
        m = gap[k][f"moments_{frame}"]
        s2 = m["drift"]["common_error_variance"]
        s1 = s2 + m["drift"]["step12"]
        t = m["variances"][1] - s2
        a = s1 / t
        b = s2 / t
        assert abs(a / b - gap[k][rkey]) < 0.001, (k, frame, a / b, gap[k][rkey])
        replicate[k][frame] = dict(
            tau_sq=t, s1_sq=s1, s2_sq=s2, ratio=a / b, a=a, b=b, lambda1=lam(a, b), lambda2=lam(b, a)
        )

os.makedirs("results", exist_ok=True)
out = dict(
    formula="a/(a+b+a*b)",
    max_abs_difference=float(check),
    examples=examples,
    replicate_examples=replicate,
)
json.dump(out, open("results/induced_coefficient.json", "w"), indent=1)
with open("results/induced_coefficient_grid.csv", "w", newline="\n") as f:
    f.write("b_over_a," + ",".join(f"{v:.6g}" for v in grid) + "\n")
    for b, row in zip(grid, Z):
        f.write(f"{b:.6g}," + ",".join(f"{v:.5g}" for v in row) + "\n")
for k, v in examples.items():
    print(k, {i: round(j, 4) for i, j in v.items()})
for k, v in replicate.items():
    for frame, d in v.items():
        print(k, "replicate", frame, {i: round(j, 4) for i, j in d.items()})
