"""Download the public NHANES files the scripts read.

    python download_data.py [target_dir]            (default: data)

Creates <target_dir>/NHANES (NHANES 1999-2004 SAS transport files and the three linked mortality
files) and <target_dir>/NHANES3 (NHANES III exam.dat and its linked mortality file), laid out as
the scripts expect: pass the two folders as the NHANES and NHANES3 arguments. Files already
present are skipped. Each download is written to a temporary name, checked, and only then renamed,
so an interrupted run or an HTML error page never leaves a bad file behind. Standard library only.

The BOLD dataset is not here: it needs credentialed access (see README.md).
"""

import os
import sys
import time
import urllib.request

PUB = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
MORT = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/{name}.dat"

# first year of each cycle (1999-2000, 2001-2002, 2003-2004) and the file-name suffix it uses
CYCLES = [1999, 2001, 2003]
SUFFIX = ["", "_B", "_C"]
FAMILIES = ["DEMO", "BPX", "BMX", "DXX", "SMQ", "DIQ"]
# laboratory files carry a different stem in each cycle
LAB = {
    "creatinine": ["LAB18", "L40_B", "L40_C"],
    "c-reactive protein": ["LAB11", "L11_B", "L11_C"],
}


def nhanes_files():
    out = []
    for fam in FAMILIES:
        for year, suf in zip(CYCLES, SUFFIX):
            out.append((fam + suf + ".xpt", PUB.format(year=year, name=fam + suf), "xpt"))
    for names in LAB.values():
        for year, name in zip(CYCLES, names):
            out.append((name + ".xpt", PUB.format(year=year, name=name), "xpt"))
    out.append(("SSCARD_A.xpt", PUB.format(year=1999, name="SSCARD_A"), "xpt"))
    for cycle in ("1999_2000", "2001_2002", "2003_2004"):
        name = f"NHANES_{cycle}_MORT_2019_PUBLIC"
        out.append((name + ".dat", MORT.format(name=name), "dat"))
    return out


NHANES3_FILES = [
    ("exam.dat", "https://wwwn.cdc.gov/nchs/data/nhanes3/1a/exam.dat", "dat"),
    (
        "NHANES_III_MORT_2019_PUBLIC.dat",
        "https://ftp.cdc.gov/pub/HEALTH_STATISTICS/NCHS/datalinkage/linked_mortality/"
        "NHANES_III_MORT_2019_PUBLIC.dat",
        "dat",
    ),
]


def looks_like_html(head):
    h = head[:2048].lstrip().lower()
    return h.startswith(b"<") or b"<html" in h or b"<!doctype" in h or b"<head" in h


def check(path, kind):
    """Return None if the file looks right, otherwise a short reason."""
    size = os.path.getsize(path)
    if size < 1000:
        return f"only {size} bytes"
    with open(path, "rb") as f:
        head = f.read(2048)
    if looks_like_html(head):
        return "an HTML page, not data"
    if kind == "xpt" and not head.startswith(b"HEADER RECORD*******LIBRARY HEADER RECORD"):
        return "not a SAS transport file"
    if kind == "dat" and b"\0" in head:
        return "binary content in a fixed-width text file"
    return None


def fetch(url, dest, kind, tries=3):
    tmp = dest + ".part"
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (data download)"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            bad = check(tmp, kind)
            if bad:
                raise ValueError(bad)
            os.replace(tmp, dest)
            return None
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            if os.path.exists(tmp):
                os.remove(tmp)
            if k < tries - 1:
                time.sleep(3 * (k + 1))
    return err


def get_all(folder, files):
    os.makedirs(folder, exist_ok=True)
    failed = []
    for name, url, kind in files:
        dest = os.path.join(folder, name)
        if os.path.exists(dest):
            bad = check(dest, kind)
            if bad is None:
                print(f"skip   {name} (already present)")
                continue
            print(f"redo   {name} (existing file is {bad})")
            os.remove(dest)
        err = fetch(url, dest, kind)
        if err:
            print(f"FAILED {name}: {err}\n       {url}")
            failed.append(name)
        else:
            print(f"got    {name} ({os.path.getsize(dest) / 1e6:.1f} MB)")
    return failed


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "data"
    failed = get_all(os.path.join(root, "NHANES"), nhanes_files())
    failed += get_all(os.path.join(root, "NHANES3"), NHANES3_FILES)
    if failed:
        print("\nNot downloaded: " + ", ".join(failed) + ". Run the script again to retry.")
        sys.exit(1)
    print(f"\nDone. Use {os.path.join(root, 'NHANES')} and {os.path.join(root, 'NHANES3')} as the")
    print("NHANES and NHANES3 arguments of the analysis scripts.")


if __name__ == "__main__":
    main()
