"""Check the format of a price forecast submission before uploading it.

Usage:  python check_submission.py <student_number>_forecast.csv [submission_template.csv]

Expected format: same as submission_template.csv, i.e. semicolon-separated (;), columns
timestamp_utc;price_q10;price_forecast;price_q90, times as dd/mm/yyyy hh:mm (UTC), values in EUR/MWh.
price_forecast is the point forecast; price_q10 and price_q90 are the 10 % and 90 % quantiles.
"""
import re, sys, os
import numpy as np
import pandas as pd

KEYS = ["timestamp_utc"]
VALUES = ["price_q10", "price_forecast", "price_q90"]


def read(path):
    """Read a semicolon- (or comma-) separated file and parse the time column."""
    with open(path, encoding="utf-8-sig") as f:
        header = f.readline()
    sep = ";" if header.count(";") >= header.count(",") else ","
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    if "timestamp_utc" in df:
        t = pd.to_datetime(df["timestamp_utc"], format="%d/%m/%Y %H:%M", errors="coerce")
        if t.isna().any():  # also accept ISO times (yyyy-mm-dd hh:mm[:ss])
            t = t.fillna(pd.to_datetime(df["timestamp_utc"], format="ISO8601", errors="coerce"))
        df["timestamp_utc"] = t
    return df, sep


def check(path, template="submission_template.csv"):
    errors, warnings = [], []
    if not re.fullmatch(r"\w+_forecast\.csv", os.path.basename(path)):
        errors.append("File name must be <student_number>_forecast.csv (e.g. up202512345_forecast.csv).")
    tpl, _ = read(template)
    try:
        sub, sep = read(path)
    except Exception as e:
        return [f"Could not read the file as CSV: {e}"], warnings
    if sep != ";":
        warnings.append("The file is comma-separated; the expected separator is ';' (accepted anyway).")
    expected = KEYS + VALUES
    if list(sub.columns) != expected:
        errors.append(f"Columns must be exactly {expected} (found {list(sub.columns)}).")
        return errors, warnings
    if sub["timestamp_utc"].isna().any():
        errors.append(f"{sub['timestamp_utc'].isna().sum()} values of 'timestamp_utc' are not valid times (use dd/mm/yyyy hh:mm).")
    if len(sub) != len(tpl):
        errors.append(f"Expected {len(tpl)} rows, found {len(sub)}.")
    if sub.duplicated(KEYS).any():
        errors.append(f"{sub.duplicated(KEYS).sum()} duplicated timestamps.")
    m = tpl[KEYS].merge(sub, on=KEYS, how="left", indicator=True)
    miss = (m["_merge"] != "both").sum()
    if miss:
        errors.append(f"{miss} rows of the template are missing in the submission.")
    v = sub[VALUES].apply(pd.to_numeric, errors="coerce")
    for c in VALUES:
        if v[c].isna().any():
            errors.append(f"{v[c].isna().sum()} values of '{c}' are empty or not numeric (use '.' as decimal separator).")
        if (v[c] == -99999).any():
            errors.append(f"-99999 is not allowed in '{c}': every row needs a forecast.")
    if (v.price_q10 > v.price_q90).any():
        errors.append(f"price_q10 > price_q90 in {(v.price_q10 > v.price_q90).sum()} rows (the 10 % quantile must not exceed the 90 % quantile).")
    out = ((v.price_forecast < v.price_q10) | (v.price_forecast > v.price_q90)).mean()
    if out > 0.05:
        warnings.append(f"The point forecast is outside [price_q10, price_q90] in {100 * out:.1f} % of the rows.")
    if np.nanmin(v.values) < -500 or np.nanmax(v.values) > 1000:
        warnings.append(f"Values between {np.nanmin(v.values):.1f} and {np.nanmax(v.values):.1f} EUR/MWh; check the units (EUR/MWh).")
    return errors, warnings


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    errs, warns = check(sys.argv[1], *(sys.argv[2:3]))
    for w in warns: print("WARNING:", w)
    for e in errs: print("ERROR:", e)
    print("Submission is VALID." if not errs else f"Submission is NOT valid ({len(errs)} error(s)).")
    sys.exit(1 if errs else 0)
