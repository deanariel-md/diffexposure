library(survival)
library(foreign)

args <- commandArgs(trailingOnly = TRUE)
dir <- if (length(args) > 0) args[1] else "."
if (requireNamespace("diffexposure", quietly = TRUE)) {
  library(diffexposure)
} else {
  here <- tryCatch(dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE)))),
                   error = function(e) ".")
  source(file.path(here, "..", "..", "R", "two_rung.R"))
}

xpt <- function(f, cols) {
  d <- read.xport(file.path(dir, f))
  names(d) <- toupper(names(d))
  d[, intersect(cols, names(d)), drop = FALSE]
}
stack <- function(files, cols) do.call(rbind, lapply(files, xpt, cols = cols))
mort <- do.call(rbind, lapply(
  c("NHANES_1999_2000_MORT_2019_PUBLIC.dat", "NHANES_2001_2002_MORT_2019_PUBLIC.dat",
    "NHANES_2003_2004_MORT_2019_PUBLIC.dat"),
  function(f) {
    m <- read.fwf(file.path(dir, f), widths = c(14, 1, 1, 3, 1, 1, 1, 4, 8, 8, 3, 3),
                  colClasses = "character")
    num <- function(x) suppressWarnings(as.numeric(x))
    data.frame(SEQN = num(substr(m[[1]], 1, 6)), eligstat = num(m[[2]]), mortstat = num(m[[3]]),
               permth_exm = num(m[[12]]))
  }))

demo <- stack(c("DEMO.xpt", "DEMO_B.xpt", "DEMO_C.xpt"), c("SEQN", "RIDAGEYR", "RIAGENDR"))

cr_part <- function(f, var, calib) {
  d <- xpt(f, c("SEQN", "LBXSCR", "LBDSCR"))
  v <- if (var %in% names(d)) var else setdiff(c("LBXSCR", "LBDSCR"), var)
  out <- data.frame(SEQN = d$SEQN, SCR = d[[v]])
  if (calib) out$SCR <- 1.013 * out$SCR + 0.147
  out
}
cr <- rbind(cr_part("LAB18.xpt", "LBXSCR", TRUE), cr_part("L40_B.xpt", "LBDSCR", FALSE),
            cr_part("L40_C.xpt", "LBXSCR", FALSE))
cys <- xpt("SSCARD_A.xpt", c("SEQN", "SSCYST"))

g <- merge(merge(merge(demo, cr, by = "SEQN"), cys, by = "SEQN"), mort, by = "SEQN")
g <- g[order(g$SEQN), ]
g <- g[g$eligstat == 1 & !is.na(g$mortstat) & !is.na(g$permth_exm), ]
g <- g[complete.cases(g[, c("SCR", "SSCYST", "RIDAGEYR", "RIAGENDR")]), ]
g <- g[g$RIDAGEYR >= 18 & g$SCR > 0.1 & g$SSCYST > 0.1, ]
female <- g$RIAGENDR == 2
k <- ifelse(female, 0.7, 0.9)
a <- ifelse(female, -0.241, -0.302)
g$egfr_cr <- 142 * pmin(g$SCR / k, 1)^a * pmax(g$SCR / k, 1)^(-1.2) * 0.9938^g$RIDAGEYR *
  ifelse(female, 1.012, 1)
g$egfr_cys <- 133 * pmin(g$SSCYST / 0.8, 1)^(-0.499) * pmax(g$SSCYST / 0.8, 1)^(-1.328) *
  0.996^g$RIDAGEYR * ifelse(female, 0.932, 1)
g$age <- g$RIDAGEYR
g$age2 <- g$age^2
g$female <- as.numeric(female)
g$time <- g$permth_exm
g$event <- g$mortstat
g <- g[g$time > 0, ]
disc <- g$egfr_cys - g$egfr_cr
g$expo <- -(disc - mean(disc)) / sd(disc)

f0 <- coxph(Surv(time, event) ~ expo + age + age2 + female, data = g, ties = "breslow")
f1 <- coxph(Surv(time, event) ~ expo + age + age2 + female + egfr_cr, data = g, ties = "breslow")
f2 <- coxph(Surv(time, event) ~ expo + age + age2 + female + egfr_cys, data = g, ties = "breslow")
ratio_g <- two_rung_ratio_identity(g$egfr_cr, g$egfr_cys, z = g[, c("age", "age2", "female")])
cat("eGFR discordance, n =", nrow(g), "deaths =", sum(g$event), "\n")
print(two_rung(f1, f2, "expo", ratio_g, fit0 = f0, exponentiate = TRUE))

# spread of measured minus estimated GFR in 1119 people: creatinine, cystatin C, average of the two
ratio_v <- two_rung_ratio_validation(15.4, 16.4, 13.9)
cat("\nwith the ratio from validation against measured GFR\n")
print(two_rung(f1, f2, "expo", ratio_v, exponentiate = TRUE))

b <- merge(merge(demo, stack(c("BPX.xpt", "BPX_B.xpt", "BPX_C.xpt"),
                             c("SEQN", "BPXSY1", "BPXSY2", "BPXSY3")), by = "SEQN"),
           mort, by = "SEQN")
b <- b[order(b$SEQN), ]
b <- b[b$eligstat == 1 & !is.na(b$mortstat) & !is.na(b$permth_exm), ]
b <- b[complete.cases(b[, c("BPXSY1", "BPXSY2", "BPXSY3", "RIDAGEYR", "RIAGENDR")]), ]
b <- b[b$RIDAGEYR >= 18 & b$BPXSY1 > 50 & b$BPXSY2 > 50 & b$BPXSY3 > 50, ]
b$age <- b$RIDAGEYR
b$age2 <- b$age^2
b$female <- as.numeric(b$RIAGENDR == 2)
b$time <- b$permth_exm
b$event <- b$mortstat
b <- b[b$time > 0, ]
b$expo <- (b$BPXSY2 - b$BPXSY1) / sd(b$BPXSY2 - b$BPXSY1)
z1 <- as.numeric(scale(b$BPXSY1))
z2 <- as.numeric(scale(b$BPXSY2))

p0 <- coxph(Surv(time, event) ~ expo + age + age2 + female, data = b, ties = "breslow")
p1 <- coxph(Surv(time, event) ~ expo + age + age2 + female + z1 + I(z1^2) + I(z1^3), data = b,
            ties = "breslow")
p2 <- coxph(Surv(time, event) ~ expo + age + age2 + female + z2 + I(z2^2) + I(z2^3), data = b,
            ties = "breslow")
covariates <- cbind(1, b$age, b$age2, b$female)
readings <- lm.fit(covariates, as.matrix(b[, c("BPXSY1", "BPXSY2", "BPXSY3")]))$residuals
ratio_b <- two_rung_ratio_three_readings(readings[, 1], readings[, 2], readings[, 3])
cat("\nblood pressure, NHANES 1999-2004, n =", nrow(b), "deaths =", sum(b$event), "\n")
print(two_rung(p1, p2, "expo", ratio_b, m1 = b$BPXSY1, m2 = b$BPXSY2,
               z = b[, c("age", "age2", "female")], fit0 = p0, exponentiate = TRUE))
