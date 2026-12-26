# Credits

## Data

- **NHANES 1999-2004** (demographics, blood pressure, body measures, dual-energy x-ray
  absorptiometry, serum creatinine, cystatin C, C-reactive protein, smoking and diabetes
  questionnaires). National Center for Health Statistics (NCHS), Centers for Disease Control and
  Prevention (CDC). Public domain. https://wwwn.cdc.gov/nchs/nhanes/
- **NHANES III 1988-1994** examination file (`exam.dat`). NCHS, CDC. Public domain.
  https://wwwn.cdc.gov/nchs/nhanes3/
- **Public-use linked mortality files, 2019 release**, for NHANES 1999-2000, 2001-2002, 2003-2004
  and NHANES III (follow-up to 31 December 2019). NCHS, CDC.
  https://www.cdc.gov/nchs/data-linkage/mortality-public.htm
- **Blood-gas and Oximetry Linked Dataset (BOLD)**, version 1.0, on PhysioNet. Credentialed
  access; not redistributed here. https://doi.org/10.13026/phvt-3277

  Matos J, Struja T, Gallifant J, et al. BOLD: Blood-gas and Oximetry Linked Dataset. Sci Data
  2024;11:535.

  Please also cite PhysioNet: Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit,
  and PhysioNet: components of a new research resource for complex physiologic signals.
  Circulation 2000;101(23):e215-e220.

  BOLD is derived from MIMIC-III, MIMIC-IV and the eICU Collaborative Research Database, which
  have their own citation requirements, listed on the BOLD page.

## Software

Python 3.12 or later:

- NumPy, https://numpy.org
- pandas, https://pandas.pydata.org
- SciPy, https://scipy.org
- statsmodels, https://www.statsmodels.org (Cox proportional hazards, `PHReg`)
- lifelines, https://lifelines.readthedocs.io (Cox fits in `nhanes3_placebo.py`)
- SymPy, https://www.sympy.org
- pyreadstat, https://github.com/Roche/pyreadstat (optional fallback reader for SAS transport
  files)

R 4.1 or later:

- survival, https://cran.r-project.org/package=survival (Cox models)
- foreign, https://cran.r-project.org/package=foreign (reading SAS transport files)

Package versions are in `requirements.txt` and `requirements-R.txt`.
