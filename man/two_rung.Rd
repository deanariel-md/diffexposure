\name{two_rung}
\alias{two_rung}
\alias{print.two_rung}
\title{Combined estimate for an exposure defined as the difference between two measurements}
\description{
When the exposure is \eqn{D = M_2 - M_1}{D = M2 - M1} and the model adjusts for one of the two
measurements, the estimate depends on which one. \code{two_rung()} takes the model adjusted for
\eqn{M_1}{M1} and the model adjusted for \eqn{M_2}{M2} and returns both estimates, the bracket
they form, the combined estimate (their weighted average with weights \eqn{1/(1+r)} and
\eqn{r/(1+r)}), and its interval. The interval allows for the correlation between the two fits
and, when \code{ratio} comes from one of the \code{two_rung_ratio_*()} functions, for the
uncertainty in the ratio.
}
\usage{
two_rung(fit1, fit2, term, ratio = NULL, m1 = NULL, m2 = NULL, z = NULL, fit0 = NULL,
         primary = 1, cluster = NULL, level = 0.95, exponentiate = FALSE)

\method{print}{two_rung}(x, digits = 3, ...)
}
\arguments{
  \item{fit1, fit2}{the model adjusted for \eqn{M_1}{M1} and the model adjusted for
    \eqn{M_2}{M2}, fitted to the same rows. \code{coxph}, \code{glm} (refit with
    \code{y = TRUE}) and \code{lm} fits are accepted.}
  \item{term}{name of the difference \eqn{D = M_2 - M_1}{D = M2 - M1} in both models.}
  \item{ratio}{the error-variance ratio \eqn{r = s_1^2 / s_2^2}{r = s1^2 / s2^2}, as a number or
    as the list returned by \code{\link{two_rung_ratio_identity}},
    \code{\link{two_rung_ratio_replicates}} or \code{\link{two_rung_ratio_three_readings}}.}
  \item{m1, m2, z}{optional: both measurements and the covariates, to run the bracket's diagnostic,
    and to estimate the ratio by the cross-sectional identity when \code{ratio} is not given.}
  \item{fit0}{optional model adjusted for neither measurement.}
  \item{primary}{which fit, 1 or 2, is the primary analysis.}
  \item{cluster}{optional cluster identifier, for repeated measurements per person.}
  \item{level}{confidence level of the intervals.}
  \item{exponentiate}{\code{TRUE} to report hazard ratios or odds ratios.}
  \item{x}{a \code{two_rung} object.}
  \item{digits}{digits to print.}
  \item{...}{ignored.}
}
\details{
With an exposure that takes two values, a failed diagnostic (a negative cross-sectional error variance) or a
ratio that is not positive, the function warns and returns the two estimates as a sensitivity
range, with no correction.
}
\value{
An object of class \code{two_rung}: a list with \code{table} (estimate and interval for each model
and for the combined estimate), \code{r}, \code{ratio_method}, \code{bracket},
\code{diagnostic_passes}, \code{error_variance_ci}, \code{equal_covariances},
\code{covariance_z}, \code{correlation_between_fits}, \code{se_if_independent},
\code{se_two_rung}, \code{gap}, \code{gap_z}, \code{share_from_choice}, \code{binary_exposure},
\code{sensitivity_only} and \code{exponentiate}.
}
\seealso{
\code{\link{two_rung_ratio_identity}}, \code{\link{two_rung_ratio_replicates}},
\code{\link{two_rung_ratio_three_readings}}
}
\examples{
set.seed(1)
n <- 2000
L <- rnorm(n, 0, 10)
m1 <- L + rnorm(n, 0, 4)
m2 <- L + rnorm(n, 0, 6)
dat <- data.frame(y = L + rnorm(n, 0, 5), d = m2 - m1, m1 = m1, m2 = m2)
fit1 <- lm(y ~ d + m1, data = dat)
fit2 <- lm(y ~ d + m2, data = dat)
two_rung(fit1, fit2, term = "d", ratio = 4^2 / 6^2)
two_rung(fit1, fit2, term = "d", m1 = dat$m1, m2 = dat$m2)
}
