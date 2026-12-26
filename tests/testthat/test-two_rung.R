simulate <- function(n = 3000, s1 = 4, s2 = 6, seed = 1) {
  set.seed(seed)
  L <- rnorm(n, 0, 10)
  m1 <- L + rnorm(n, 0, s1)
  m2 <- L + rnorm(n, 0, s2)
  data.frame(y = 0.5 * L + rnorm(n, 0, 5), d = m2 - m1, m1 = m1, m2 = m2)
}

test_that("the M2-adjusted coefficient is the M1-adjusted one minus the coefficient of M1", {
  # d = m2 - m1, so b_d * d + b_1 * m1 = (b_d - b_1) * d + b_1 * m2: the two fits are one model
  dat <- simulate()
  fit1 <- lm(y ~ d + m1, data = dat)
  fit2 <- lm(y ~ d + m2, data = dat)
  expect_equal(unname(coef(fit2)["d"]), unname(coef(fit1)["d"] - coef(fit1)["m1"]),
               tolerance = 1e-8)
  out <- two_rung(fit1, fit2, term = "d", ratio = 1)
  expect_equal(out$gap, unname(coef(fit1)["m1"]), tolerance = 1e-8)
})

test_that("the combined estimate lies inside the bracket for every positive ratio", {
  dat <- simulate()
  fit1 <- lm(y ~ d + m1, data = dat)
  fit2 <- lm(y ~ d + m2, data = dat)
  b <- c(coef(fit1)["d"], coef(fit2)["d"])
  for (r in c(0.01, 0.2, 0.5, 1, 2, 5, 100)) {
    out <- suppressWarnings(two_rung(fit1, fit2, term = "d", ratio = r))
    theta <- out$table$estimate[out$table$model == "combined estimate"]
    expect_gte(theta, min(b) - 1e-12)
    expect_lte(theta, max(b) + 1e-12)
    expect_equal(theta, unname((b[1] + r * b[2]) / (1 + r)), tolerance = 1e-10)
  }
})

test_that("with the true ratio the combined estimate recovers the null of the difference", {
  # y depends on L only, so the difference has no effect; with r = s1^2 / s2^2 the
  # combined estimate is centred on zero while the two adjusted fits are not
  dat <- simulate(n = 20000, seed = 3)
  fit1 <- lm(y ~ d + m1, data = dat)
  fit2 <- lm(y ~ d + m2, data = dat)
  out <- two_rung(fit1, fit2, term = "d", ratio = 4^2 / 6^2)
  tab <- out$table
  est <- tab[tab$model == "combined estimate", ]
  expect_lt(est$lower, 0)
  expect_gt(est$upper, 0)
  expect_gt(abs(coef(fit1)["d"]), 5 * abs(est$estimate))
})

test_that("the three ratio estimators return a positive ratio near the truth", {
  set.seed(4)
  n <- 20000
  L <- rnorm(n, 0, 10)
  r_id <- two_rung_ratio_identity(L + rnorm(n, 0, 4), L + rnorm(n, 0, 6))
  expect_true(r_id$diagnostic_passes)
  expect_equal(r_id$r, 16 / 36, tolerance = 0.1)
  r_rep <- two_rung_ratio_replicates(L + rnorm(n, 0, 4), L + rnorm(n, 0, 4),
                                     L + rnorm(n, 0, 6), L + rnorm(n, 0, 6))
  expect_equal(r_rep$r, 16 / 36, tolerance = 0.1)
  r_3 <- two_rung_ratio_three_readings(L + rnorm(n, 0, 4), L + rnorm(n, 0, 6), L + rnorm(n, 0, 5))
  expect_equal(r_3$r, 16 / 36, tolerance = 0.1)
  expect_true(r_3$equal_covariances)
})

test_that("a validation study gives the ratio when the errors are correlated and the reference has error", {
  set.seed(6)
  n <- 200000
  shared <- rnorm(n, 0, 6)
  e1 <- shared + rnorm(n, 0, 7)
  e2 <- shared + rnorm(n, 0, 9)
  reference <- rnorm(n, 0, 5)
  r <- two_rung_ratio_validation(sd(e1 - reference), sd(e2 - reference),
                                 sd((e1 + e2) / 2 - reference))
  expect_equal(r, 49 / 81, tolerance = 0.02)
  expect_equal(two_rung_ratio_validation(15.4, 16.4, 13.9), 0.765, tolerance = 0.001)
  expect_error(two_rung_ratio_validation(1, 5, 4))
})
