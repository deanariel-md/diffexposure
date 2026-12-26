\name{two_rung_ratio}
\alias{two_rung_ratio}
\alias{two_rung_ratio_identity}
\alias{two_rung_ratio_replicates}
\alias{two_rung_ratio_three_readings}
\alias{two_rung_ratio_validation}
\title{Error-variance ratio for the combined estimate}
\description{
Four ways to obtain \eqn{r = s_1^2 / s_2^2}{r = s1^2 / s2^2}, the ratio of the error variances of
the two measurements. \code{\link{two_rung}} accepts the result of each as its \code{ratio}
argument. The first three use the data and return a list that carries each person's contribution to
the ratio, so the interval of the combined estimate allows for the uncertainty in \eqn{r}. The
fourth uses published results and returns one number, which the interval treats as known.
}
\usage{
two_rung_ratio_identity(m1, m2, z = NULL)
two_rung_ratio_replicates(m1a, m1b, m2a, m2b)
two_rung_ratio_three_readings(x1, x2, x3, pair = c(1, 2))
two_rung_ratio_validation(spread1, spread2, spread_average)
}
\arguments{
  \item{m1, m2}{the two measurements, one value per row of the fitted models.}
  \item{z}{optional covariates (a matrix or data frame) to residualise on.}
  \item{m1a, m1b}{two measurements of each person by the first instrument.}
  \item{m2a, m2b}{two measurements of each person by the second instrument.}
  \item{x1, x2, x3}{three readings of each person by one instrument.}
  \item{pair}{which two of the three readings are \eqn{M_1}{M1} and \eqn{M_2}{M2}.}
  \item{spread1, spread2, spread_average}{spread of the difference from the reference standard for
    the first measurement, the second, and the average of the two.}
}
\details{
\code{two_rung_ratio_identity()} uses the cross-sectional identity: the covariance of the two
measurements estimates the variance of the true value, and each variance minus that covariance
estimates an error variance. With \code{z}, both measurements are first residualised on the
covariates. It also reports whether the bracket's diagnostic passes (both error variances
non-negative).

\code{two_rung_ratio_replicates()} uses duplicate measurements by each instrument and assumes the
two instruments' errors are independent.

\code{two_rung_ratio_three_readings()} uses three readings by one instrument, as in a blood
pressure examination. It gives each reading's error variance and tests whether the covariances
between readings are equal.

\code{two_rung_ratio_validation()} uses a study that compared both measurements with a reference
standard in the same people. It needs the spread (interquartile range or standard deviation) of the
difference from the reference for each measurement and for the average of the two. Error that the
two measurements share, and error in the reference, cancel.
}
\value{
\code{two_rung_ratio_validation()} returns the ratio. The others return a list with \code{r}, \code{influence}, \code{s1sq}, \code{s2sq} and \code{method}, and further
elements that depend on the method: \code{s1sq_ci}, \code{s2sq_ci} and \code{diagnostic_passes}
for the identity; \code{error_variances}, \code{covariances}, \code{covariance_z} and
\code{equal_covariances} for three readings.
}
\seealso{\code{\link{two_rung}}}
\examples{
set.seed(2)
n <- 2000
L <- rnorm(n, 0, 10)
x <- sapply(1:3, function(k) L + rnorm(n, 0, 5))
two_rung_ratio_three_readings(x[, 1], x[, 2], x[, 3])$r
two_rung_ratio_identity(L + rnorm(n, 0, 4), L + rnorm(n, 0, 6))$r
two_rung_ratio_validation(15.4, 16.4, 13.9)
}
