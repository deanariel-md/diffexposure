#' @importFrom stats coef lm.fit model.frame model.matrix model.response qnorm residuals
#'   var vcov weights
#' @noRd
NULL
two_rung_influence <- function(fit, term) {
  if (inherits(fit, "coxph")) {
    u <- residuals(fit, type = "dfbeta")
    u <- matrix(u, ncol = length(coef(fit)), dimnames = list(NULL, names(coef(fit))))
    return(unname(u[, term]))
  }
  if (inherits(fit, "lm")) {
    X <- model.matrix(fit)
    if (inherits(fit, "glm")) {
      w <- fit$weights
      e <- fit$residuals
    } else {
      w <- if (is.null(weights(fit))) rep(1, nrow(X)) else weights(fit)
      e <- residuals(fit)
    }
    X <- X[, !is.na(coef(fit)), drop = FALSE]
    A <- solve(crossprod(X * sqrt(w)))
    return(unname(((X * (w * e)) %*% A)[, term]))
  }
  stop("fit must be a coxph, glm or lm model")
}

two_rung_response <- function(fit) {
  if (inherits(fit, "coxph") || inherits(fit, "glm")) {
    if (is.null(fit$y)) stop("refit with y = TRUE so the rows of the two fits can be compared")
    return(as.matrix(fit$y))
  }
  as.matrix(model.response(model.frame(fit)))
}

two_rung_exposure <- function(fit, term) {
  X <- model.matrix(fit)
  if (!term %in% colnames(X)) stop("term '", term, "' is not in the model")
  unname(X[, term])
}

two_rung_variance_ci <- function(est, infl, z = qnorm(0.975)) {
  se <- sqrt(sum(infl^2))
  c(estimate = est, lower = est - z * se, upper = est + z * se)
}

#' Error-variance ratio for the combined estimate
#'
#' Four ways to obtain `r = s1^2 / s2^2`, the ratio of the error variances of the two
#' measurements. `two_rung()` accepts the result of each as its `ratio` argument. The first three
#' use the data and return a list that carries each person's contribution to the ratio, so the
#' interval of the combined estimate allows for the uncertainty in `r`. The fourth uses published
#' results and returns one number, which the interval treats as known.
#'
#' `two_rung_ratio_identity()` uses the cross-sectional identity: the covariance of the two
#' measurements estimates the variance of the true value, and each variance minus that covariance
#' estimates an error variance. With `z`, both measurements are first residualised on the
#' covariates. It also reports whether the bracket's diagnostic passes (both error variances
#' non-negative).
#'
#' `two_rung_ratio_replicates()` uses duplicate measurements by each instrument and assumes the two
#' instruments' errors are independent.
#'
#' `two_rung_ratio_three_readings()` uses three readings by one instrument, as in a blood pressure
#' examination. It gives each reading's error variance and tests whether the covariances between
#' readings are equal; `pair` picks which two readings play `M1` and `M2`.
#'
#' `two_rung_ratio_validation()` uses a study that compared both measurements with a reference
#' standard in the same people. It needs the spread (interquartile range or standard deviation) of
#' the difference from the reference for each measurement and for the average of the two. Error that
#' the two measurements share, and error in the reference, cancel.
#'
#' @param m1,m2 the two measurements, one value per row of the fitted models.
#' @param z optional covariates (a matrix or data frame) to residualise on.
#' @param m1a,m1b two measurements of each person by the first instrument.
#' @param m2a,m2b two measurements of each person by the second instrument.
#' @param x1,x2,x3 three readings of each person by one instrument.
#' @param pair which two of the three readings are `M1` and `M2`.
#' @param spread1,spread2,spread_average spread of the difference from the reference standard for the
#'   first measurement, the second, and the average of the two.
#' @return `two_rung_ratio_validation()` returns the ratio. The others return a list with `r`, `influence`, `s1sq`, `s2sq` and `method`, and further elements
#'   that depend on the method: `s1sq_ci`, `s2sq_ci` and `diagnostic_passes` for the identity;
#'   `error_variances`, `covariances`, `covariance_z` and `equal_covariances` for three readings.
#' @examples
#' set.seed(2)
#' n <- 2000
#' L <- rnorm(n, 0, 10)
#' x <- sapply(1:3, function(k) L + rnorm(n, 0, 5))
#' two_rung_ratio_three_readings(x[, 1], x[, 2], x[, 3])$r
#' two_rung_ratio_identity(L + rnorm(n, 0, 4), L + rnorm(n, 0, 6))$r
#' two_rung_ratio_validation(15.4, 16.4, 13.9)
#' @name two_rung_ratio
#' @export
two_rung_ratio_identity <- function(m1, m2, z = NULL) {
  if (!is.null(z)) {
    Z <- cbind(as.matrix(z), 1)
    m1 <- lm.fit(Z, m1)$residuals
    m2 <- lm.fit(Z, m2)$residuals
  }
  n <- length(m1)
  c1 <- m1 - mean(m1)
  c2 <- m2 - mean(m2)
  a <- (sum(c1 * c1) - sum(c1 * c2)) / (n - 1)
  b <- (sum(c2 * c2) - sum(c1 * c2)) / (n - 1)
  r <- a / b
  u <- (c1 * c1 - c1 * c2 - a) / n
  v <- (c2 * c2 - c1 * c2 - b) / n
  list(r = r, influence = (u - r * v) / b, s1sq = a, s2sq = b,
       s1sq_ci = two_rung_variance_ci(a, u), s2sq_ci = two_rung_variance_ci(b, v),
       diagnostic_passes = a >= 0 && b >= 0, method = "cross-sectional identity")
}

#' @rdname two_rung_ratio
#' @export
two_rung_ratio_replicates <- function(m1a, m1b, m2a, m2b) {
  d1 <- m1a - m1b
  d2 <- m2a - m2b
  n <- length(d1)
  v1 <- var(d1)
  v2 <- var(d2)
  p1 <- ((d1 - mean(d1))^2 - v1) / n
  p2 <- ((d2 - mean(d2))^2 - v2) / n
  r <- v1 / v2
  list(r = r, influence = (p1 - r * p2) / v2, s1sq = v1 / 2, s2sq = v2 / 2,
       method = "replicates")
}

#' @rdname two_rung_ratio
#' @export
two_rung_ratio_three_readings <- function(x1, x2, x3, pair = c(1, 2)) {
  n <- length(x1)
  dv <- function(a, b) {
    d <- a - b
    list(v = var(d), p = ((d - mean(d))^2 - var(d)) / n)
  }
  d12 <- dv(x1, x2)
  d13 <- dv(x1, x3)
  d23 <- dv(x2, x3)
  s <- c((d12$v + d13$v - d23$v) / 2, (d12$v - d13$v + d23$v) / 2, (-d12$v + d13$v + d23$v) / 2)
  ps <- list((d12$p + d13$p - d23$p) / 2, (d12$p - d13$p + d23$p) / 2, (-d12$p + d13$p + d23$p) / 2)
  cv <- function(a, b) {
    ca <- a - mean(a)
    cb <- b - mean(b)
    k <- sum(ca * cb) / (n - 1)
    list(k = k, p = (ca * cb - k) / n)
  }
  k12 <- cv(x1, x2)
  k13 <- cv(x1, x3)
  k23 <- cv(x2, x3)
  zdiff <- function(a, b) (a$k - b$k) / sqrt(sum((a$p - b$p)^2))
  covz <- c("12 v 13" = zdiff(k12, k13), "12 v 23" = zdiff(k12, k23), "13 v 23" = zdiff(k13, k23))
  j <- pair[1]
  k <- pair[2]
  r <- s[j] / s[k]
  list(r = r, influence = (ps[[j]] - r * ps[[k]]) / s[k], s1sq = s[j], s2sq = s[k],
       error_variances = s, covariances = c(k12$k, k13$k, k23$k), covariance_z = covz,
       equal_covariances = all(abs(covz) < qnorm(0.975)), method = "three readings")
}

#' @rdname two_rung_ratio
#' @export
two_rung_ratio_validation <- function(spread1, spread2, spread_average) {
  v1 <- spread1^2
  v2 <- spread2^2
  shared <- (4 * spread_average^2 - v1 - v2) / 2
  if (v1 <= shared || v2 <= shared) {
    stop("the three spreads leave no separate error for one of the measurements")
  }
  (v1 - shared) / (v2 - shared)
}

#' Combined estimate for an exposure defined as the difference between two measurements
#'
#' When the exposure is `D = M2 - M1` and the model adjusts for one of the two measurements, the
#' estimate depends on which one. `two_rung()` takes the model adjusted for `M1` and the model
#' adjusted for `M2` and returns both estimates, the bracket they form, the combined estimate
#' (their weighted average with weights `1 / (1 + r)` and `r / (1 + r)`), and its interval. The
#' interval allows for the correlation between the two fits and, when `ratio` comes from a
#' `two_rung_ratio_*()` function, for the uncertainty in the ratio.
#'
#' With an exposure that takes two values, a failed diagnostic or a ratio that is not positive, the function
#' returns the two estimates as a sensitivity range and computes no correction.
#'
#' @param fit1,fit2 the model adjusted for `M1` and the model adjusted for `M2`, fitted to the
#'   same rows. `coxph`, `glm` (refit with `y = TRUE`) and `lm` fits are accepted.
#' @param term name of the difference `D = M2 - M1` in both models.
#' @param ratio the error-variance ratio `s1^2 / s2^2`, as a number or as the list returned by a
#'   `two_rung_ratio_*()` function.
#' @param m1,m2,z optional: both measurements and the covariates, to run the bracket's diagnostic,
#'   and to estimate the ratio by the identity when `ratio` is not given.
#' @param fit0 optional model adjusted for neither measurement.
#' @param primary which fit, 1 or 2, is the primary analysis.
#' @param cluster optional cluster identifier, for repeated measurements per person.
#' @param level confidence level of the intervals.
#' @param exponentiate `TRUE` to report hazard ratios or odds ratios.
#' @param x a `two_rung` object.
#' @param digits digits to print.
#' @param ... ignored.
#' @return An object of class `two_rung`: a list with `table` (estimate and interval for each
#'   model and for the combined estimate), `r`, `ratio_method`, `bracket`, `diagnostic_passes`,
#'   `error_variance_ci`, `equal_covariances`, `covariance_z`, `correlation_between_fits`,
#'   `se_if_independent`, `se_two_rung`, `gap`, `gap_z`, `share_from_choice`, `binary_exposure`,
#'   `sensitivity_only` and `exponentiate`.
#' @seealso [two_rung_ratio_identity()], [two_rung_ratio_replicates()],
#'   [two_rung_ratio_three_readings()]
#' @examples
#' set.seed(1)
#' n <- 2000
#' L <- rnorm(n, 0, 10)
#' m1 <- L + rnorm(n, 0, 4)
#' m2 <- L + rnorm(n, 0, 6)
#' dat <- data.frame(y = L + rnorm(n, 0, 5), d = m2 - m1, m1 = m1, m2 = m2)
#' fit1 <- lm(y ~ d + m1, data = dat)
#' fit2 <- lm(y ~ d + m2, data = dat)
#' two_rung(fit1, fit2, term = "d", ratio = 4^2 / 6^2)
#' two_rung(fit1, fit2, term = "d", m1 = dat$m1, m2 = dat$m2)
#' @export
two_rung <- function(fit1, fit2, term, ratio = NULL, m1 = NULL, m2 = NULL, z = NULL, fit0 = NULL,
                     primary = 1, cluster = NULL, level = 0.95, exponentiate = FALSE) {
  diag <- if (!is.null(m1) && !is.null(m2)) two_rung_ratio_identity(m1, m2, z) else NULL
  if (is.null(ratio)) {
    if (is.null(diag)) stop("give the ratio, or both measurements so the identity can estimate it")
    ratio <- diag
  }
  if (is.null(diag) && is.list(ratio) && !is.null(ratio$s1sq_ci)) diag <- ratio
  y1 <- two_rung_response(fit1)
  y2 <- two_rung_response(fit2)
  x1 <- two_rung_exposure(fit1, term)
  x2 <- two_rung_exposure(fit2, term)
  if (!isTRUE(all.equal(y1, y2, check.attributes = FALSE)) ||
      !isTRUE(all.equal(x1, x2, check.attributes = FALSE))) {
    stop("the two fits must use the same rows, in the same order, with the same exposure")
  }
  binary <- length(unique(x1)) <= 2
  if (binary) {
    warning("the exposure takes two values: the bracket and the correction cover a continuous ",
            "difference, so only the two estimates are returned, as a sensitivity range")
  }
  b1 <- unname(coef(fit1)[term])
  b2 <- unname(coef(fit2)[term])
  p1 <- two_rung_influence(fit1, term)
  p2 <- two_rung_influence(fit2, term)
  if (is.list(ratio)) {
    r <- ratio$r
    rho <- ratio$influence
    if (length(rho) != length(p1)) stop("the ratio must come from the rows the fits use")
  } else {
    r <- ratio
    rho <- NULL
  }
  failed <- !binary && (!is.finite(r) || r <= 0 || (!is.null(diag) && !diag$diagnostic_passes))
  if (failed) {
    warning("the diagnostic fails or the ratio is not positive: only the two estimates are ",
            "returned, as a sensitivity range")
  }
  sens_only <- binary || failed
  if (!is.null(cluster) && length(cluster) != length(p1)) stop("cluster must have one value per row")
  agg <- function(x) if (is.null(cluster)) x else rowsum(x, cluster)[, 1]
  w1 <- 1 / (1 + r)
  w2 <- r / (1 + r)
  theta <- w1 * b1 + w2 * b2
  phi <- w1 * p1 + w2 * p2
  if (!is.null(rho)) phi <- phi + (b2 - b1) / (1 + r)^2 * rho
  se_theta <- sqrt(sum(agg(phi)^2))
  corr <- sum(agg(p1) * agg(p2)) / sqrt(sum(agg(p1)^2) * sum(agg(p2)^2))
  se_gap <- sqrt(sum(agg(p1 - p2)^2))
  z <- qnorm(1 - (1 - level) / 2)
  se_fit <- function(f, p) {
    if (is.null(cluster)) sqrt(vcov(f)[term, term]) else sqrt(sum(agg(p)^2))
  }
  b0 <- if (is.null(fit0)) NA else unname(coef(fit0)[term])
  se0 <- if (is.null(fit0)) NA else se_fit(fit0, two_rung_influence(fit0, term))
  est <- c(b0, b1, b2, theta)
  se <- c(se0, se_fit(fit1, p1), se_fit(fit2, p2), se_theta)
  tab <- data.frame(
    model = c("adjusted for neither", "adjusted for M1", "adjusted for M2", "combined estimate"),
    estimate = est, lower = est - z * se, upper = est + z * se
  )
  if (sens_only) tab$estimate[4] <- NA
  if (exponentiate) tab[, 2:4] <- exp(tab[, 2:4])
  tab <- tab[!is.na(tab$estimate), ]
  bp <- c(b1, b2)[primary]
  pp <- list(p1, p2)[[primary]]
  share <- 1 - theta / bp
  phi_share <- -(phi * bp - theta * pp) / bp^2
  se_share <- sqrt(sum(agg(phi_share)^2))
  out <- list(
    table = tab,
    r = r,
    ratio_method = if (is.list(ratio)) ratio$method else "supplied",
    bracket = if (exponentiate) exp(range(c(b1, b2))) else range(c(b1, b2)),
    diagnostic_passes = if (!is.null(diag)) diag$diagnostic_passes else NA,
    error_variance_ci = if (!is.null(diag)) rbind(M1 = diag$s1sq_ci, M2 = diag$s2sq_ci) else NULL,
    equal_covariances = if (is.list(ratio) && !is.null(ratio$equal_covariances)) ratio$equal_covariances else NA,
    covariance_z = if (is.list(ratio)) ratio$covariance_z else NULL,
    correlation_between_fits = corr,
    se_if_independent = sqrt(w1^2 * se[2]^2 + w2^2 * se[3]^2),
    se_two_rung = se_theta,
    gap = b1 - b2,
    gap_z = (b1 - b2) / se_gap,
    share_from_choice = if (sens_only) c(estimate = NA, lower = NA, upper = NA) else
      c(estimate = share, lower = share - z * se_share, upper = share + z * se_share),
    binary_exposure = binary,
    sensitivity_only = sens_only,
    exponentiate = exponentiate
  )
  class(out) <- "two_rung"
  out
}

#' @rdname two_rung
#' @export
print.two_rung <- function(x, digits = 3, ...) {
  tab <- x$table
  tab[, 2:4] <- round(tab[, 2:4], digits)
  print(tab, row.names = FALSE)
  cat("\nerror-variance ratio r = s1^2/s2^2:", round(x$r, digits), paste0("(", x$ratio_method, ")"), "\n")
  if (!is.null(x$error_variance_ci)) {
    ci <- signif(x$error_variance_ci, 3)
    cat("cross-sectional error variances:",
        paste0("M1 ", ci[1, 1], " (", ci[1, 2], " to ", ci[1, 3], "),"),
        paste0("M2 ", ci[2, 1], " (", ci[2, 2], " to ", ci[2, 3], ")"), "\n")
  }
  if (!is.na(x$equal_covariances)) {
    cat("equal covariances between readings:", if (x$equal_covariances) "yes" else "no",
        paste0("(largest |z| ", round(max(abs(x$covariance_z)), 1), ")"), "\n")
  }
  cat(if (isTRUE(x$sensitivity_only)) "sensitivity range:" else "bracket:",
      paste(round(x$bracket, digits), collapse = " to "))
  if (!is.na(x$diagnostic_passes)) {
    cat(if (x$diagnostic_passes) "  (diagnostic passes)" else "  (diagnostic fails: sensitivity range only)")
  }
  cat("\ncorrelation between the two adjusted fits:", round(x$correlation_between_fits, digits), "\n")
  cat("gap between the two estimates (model scale):", round(x$gap, 4), "\n")
  if (isTRUE(x$sensitivity_only)) {
    cat("the two estimates are a sensitivity range; no correction is computed\n")
    return(invisible(x))
  }
  s <- round(100 * x$share_from_choice, 1)
  cat("share of the primary log estimate that depends on the choice of measurement: ",
      s[1], "% (", s[2], "% to ", s[3], "%)\n", sep = "")
  invisible(x)
}
