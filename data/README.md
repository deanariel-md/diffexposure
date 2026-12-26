# Data

Nothing in this folder is tracked except this note. `python download_data.py data` fills
`data/NHANES` (the public NHANES 1999-2004 files and their linked mortality files) and
`data/NHANES3` (the NHANES III examination file and its linked mortality file) from the CDC; both
are public and need no application. The occult hypoxaemia scripts also need the Blood-gas and
Oximetry Linked Dataset (BOLD), which is on PhysioNet under credentialed access
(https://doi.org/10.13026/phvt-3277): you need a PhysioNet account, the required human-subjects
training and a signed data use agreement, and the terms do not allow the file to be redistributed,
so it is not here. After download, put version 1.0 at `data/BOLD/bold_dataset.csv`. `run_all.py`
skips the BOLD scripts when that file is missing.
