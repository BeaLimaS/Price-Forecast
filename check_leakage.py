"""Check that a forecasting script uses only the information available when the forecast is launched (no look-ahead).

Usage (in the folder with your script and the data files):
  python check_leakage.py forecast.py            # or forecast.ipynb
  python check_leakage.py forecast.py --cuts 3   # more cut days (more runs, more checks)

How it works
  Your script is run several times in temporary copies of your folder (only your source files are copied,
  not data, pickles or other saved results):
    1. with the original data files -> reference forecasts;
    2. for each "cut day" C (a target day, whose forecast is launched on day C-1), with a modified test file in
       which every value that is NOT yet known at that time (prices of day C and later, observed_* of day C-1
       and later, forecasts after C 23:00 UTC) is replaced by other plausible values.
  A script that respects the information set gives exactly the same forecasts (point, Q10 and Q90) for all the
  days up to C in both runs. If any of these forecasts changes, the script used information from the future
  (e.g., the price of the target day or of the previous hour, observed values of the previous day, centred
  moving averages, backward filling of missing values, scaling or training with test data). The check then repeats the run of the failing cut
  perturbing one group of variables at a time, to show which group is used too early.

Requirements for the script: it reads Price_dataset_train.csv and Price_dataset_test.csv from its own folder,
runs from top to bottom without user input, is deterministic (fixed random seeds) and writes one file
<student_number>_forecast.csv in its folder.
"""
import argparse, glob, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from price_utils import load_dataset, cutoffs, observed_cols, FORECAST_COLS, PRICE, FMT  # noqa: E402

COLS = ["price_q10", "price_forecast", "price_q90"]
SOURCE_EXT = {".py", ".ipynb", ".txt", ".md", ".json", ".yaml", ".yml", ".cfg", ".ini", ".toml", ".r"}
MAX_SMALL = 200_000     # bytes: larger text files are not copied
DATA_FILES = ["Price_dataset_train.csv", "Price_dataset_test.csv", "submission_template.csv"]
SHIFT_DAYS = 91         # perturbed values are taken from 13 weeks earlier (plausible values)
GROUPS = {"spot_price": "price", "observed": "observed_*", "forecast": "forecasts/NWP/capacities"}


# ------------------------------------------------------------------ running the student's script
def notebook_to_script(nb_path, py_path):
    nb = json.load(open(nb_path, encoding="utf-8"))
    lines = ["import matplotlib; matplotlib.use('Agg')",
             "try:\n    from IPython.display import display\nexcept Exception:\n    display = print"]
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for l in src.splitlines():
            s = l.lstrip()
            lines.append(("# " + l) if s.startswith(("!", "%")) or "get_ipython()" in s else l)
    open(py_path, "w", encoding="utf-8").write("\n".join(lines) + "\n")


def make_copy(src_dir, script, data_dir, test_df=None):
    """Temporary copy of the student's folder (source files only) with the data files of data_dir; the test
    file is replaced by test_df if given."""
    sb = tempfile.mkdtemp(prefix="leak_")
    for p in glob.glob(os.path.join(src_dir, "**", "*"), recursive=True):
        if not os.path.isfile(p) or "__MACOSX" in p or "__pycache__" in p or ".ipynb_checkpoints" in p:
            continue
        ext = os.path.splitext(p)[1].lower()
        if ext in (".py", ".ipynb", ".r") or (ext in SOURCE_EXT and os.path.getsize(p) <= MAX_SMALL):
            dst = os.path.join(sb, os.path.relpath(p, src_dir))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(p, dst)
    run_dir = os.path.join(sb, os.path.relpath(os.path.dirname(os.path.abspath(script)), src_dir))
    os.makedirs(run_dir, exist_ok=True)
    for f in DATA_FILES + ["price_utils.py"]:
        if f == "price_utils.py" and os.path.exists(os.path.join(run_dir, f)):
            continue                                   # keep the student's copy if there is one
        shutil.copy2(os.path.join(data_dir, f), os.path.join(run_dir, f))
    if test_df is not None:
        for p in glob.glob(os.path.join(sb, "**", "Price_dataset_test*.csv"), recursive=True) + \
                [os.path.join(run_dir, "Price_dataset_test.csv")]:
            test_df.to_csv(p, sep=";", index=False)
    return sb, run_dir


def run_script(script, run_dir, timeout, log):
    name = os.path.basename(script)
    t0 = time.time()
    if name.lower().endswith(".ipynb"):
        notebook_to_script(os.path.join(run_dir, name), os.path.join(run_dir, "_notebook_as_script.py"))
        name = "_notebook_as_script.py"
    cmd = ["Rscript", name] if name.lower().endswith(".r") else [sys.executable, name]
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0", PRICE_LEAKAGE_CHECK="1")   # lets a notebook skip work during the check
    for f in glob.glob(os.path.join(run_dir, "*_forecast.csv")):
        os.remove(f)
    try:
        r = subprocess.run(cmd, cwd=run_dir, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return None, f"timeout after {timeout} s"
    log.write(f"\n===== run in {run_dir} ({time.time() - t0:.0f} s, exit {r.returncode})\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}\n")
    if r.returncode != 0:
        return None, "the script failed:\n" + r.stderr[-1500:]
    outs = sorted(glob.glob(os.path.join(run_dir, "*_forecast.csv")), key=os.path.getmtime)
    if not outs:
        return None, "the script did not write a *_forecast.csv file in its folder"
    return read_forecast(outs[-1]), f"{time.time() - t0:.0f} s"


def read_forecast(path):
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [c.strip() for c in df.columns]
    df.index = pd.to_datetime(df.pop("timestamp_utc"), format=FMT)
    missing = [c for c in COLS if c not in df]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df[COLS].apply(pd.to_numeric, errors="coerce")


# ------------------------------------------------------------------ perturbation of the future
def perturbed_test(data_dir, cut, groups=("spot_price", "observed", "forecast")):
    """Raw test table in which the values not known when the forecast of target day `cut` is launched (on the day before) are replaced."""
    tr = load_dataset(os.path.join(data_dir, "Price_dataset_train.csv"), missing_as_nan=False)
    te = load_dataset(os.path.join(data_dir, "Price_dataset_test.csv"), missing_as_nan=False)
    full = pd.concat([tr, te])
    c = cutoffs(cut)
    out = te.copy()
    sel = {"spot_price": ([PRICE], c["price"]),
           "observed": (observed_cols(te.columns), c["observed"]),
           "forecast": ([x for x in FORECAST_COLS if x in te.columns], c["forecast"])}
    for g in groups:
        cols, last = sel[g]
        rows = out.index[out.index > last]
        src = full.reindex(rows - pd.Timedelta(days=SHIFT_DAYS))[cols].values
        out.loc[rows, cols] = src
    out.insert(0, "timestamp_utc", out.index.strftime(FMT))
    return out.reset_index(drop=True)


def compare(ref, new, upto, tol):
    """Max |difference| per day for the days <= upto, and whether later days changed at all."""
    d = (ref - new.reindex(ref.index)).abs().max(axis=1)
    before = d[d.index < upto + pd.Timedelta(days=1)]
    after = d[d.index >= upto + pd.Timedelta(days=2)]
    per_day = before.groupby(before.index.normalize()).max()
    return per_day[per_day > tol], float(after.max()) if len(after) else np.nan


def choose_cuts(days, n, seed):
    rng = np.random.default_rng(seed)
    inner = days[14:-14]
    parts = np.array_split(np.arange(len(inner)), n)
    return [inner[int(rng.choice(p))] for p in parts]


def check(script, data_dir=HERE, n_cuts=2, timeout=1800, tol=0.01, seed=None, log_path=None, keep=False):
    """Run the leakage check. Returns (passed, lines, reference_forecast)."""
    script = os.path.abspath(script)
    src_dir = os.path.dirname(script)
    log = open(log_path or os.path.join(src_dir, "check_leakage.log"), "w", encoding="utf-8")
    te = load_dataset(os.path.join(data_dir, "Price_dataset_test.csv"))
    days = pd.date_range(te.index[0].normalize(), te.index[-1].normalize(), freq="D")
    seed = int(time.time()) % 100000 if seed is None else seed
    cuts = choose_cuts(days, n_cuts, seed)
    lines = [f"Leakage check of {script}", f"cut days: {', '.join(f'{c:%d/%m/%Y}' for c in cuts)} (seed {seed})"]
    sandboxes = []

    def run(test_df=None):
        sb, rd = make_copy(src_dir, script, data_dir, test_df)
        sandboxes.append(sb)
        return run_script(script, rd, timeout, log)

    ok = True
    ref, msg = run()
    if ref is None:
        lines.append("ERROR in the run with the original data: " + msg)
        ok = False
    else:
        lines.append(f"run with the original data: {len(ref)} rows ({msg})")
        for cut in cuts:
            new, msg = run(perturbed_test(data_dir, cut))
            if new is None:
                lines.append(f"cut {cut:%d/%m/%Y}: ERROR " + msg)
                ok = False
                continue
            bad, after = compare(ref, new, cut, tol)
            if bad.empty:
                lines.append(f"cut {cut:%d/%m/%Y}: OK - forecasts up to {cut:%d/%m/%Y} unchanged ({msg})"
                             + ("" if after > tol else "  [WARNING: the forecasts after the cut did not change either]"))
                continue
            ok = False
            changed = ", ".join(f"{d:%d/%m/%Y}: {v:.2f}" for d, v in bad.tail(3).items())
            ref2, _ = run()
            if ref2 is not None and not compare(ref, ref2, days[-1], tol)[0].empty:
                lines.append(f"cut {cut:%d/%m/%Y}: NOT DETERMINISTIC - the script gives different forecasts with the SAME data. "
                             "Fix all random seeds (numpy, random, sklearn random_state, torch...) and run the check again.")
                break
            lines.append(f"cut {cut:%d/%m/%Y}: LEAKAGE - forecasts of {len(bad)} day(s) up to the cut changed when only "
                         f"future information was modified (max |change| per day, e.g. {changed})")
            for g in GROUPS:
                new_g, _ = run(perturbed_test(data_dir, cut, groups=(g,)))
                if new_g is not None:
                    bad_g, _ = compare(ref, new_g, cut, tol)
                    if not bad_g.empty:
                        lines.append(f"   uses {GROUPS[g]} values that are not known when the forecast is launched "
                                     f"(changed days up to the cut: {len(bad_g)})")
    lines.append("RESULT: " + ("PASSED - no use of future information detected" if ok else "FAILED"))
    log.close()
    if not keep:
        for sb in sandboxes:
            shutil.rmtree(sb, ignore_errors=True)
    return ok, lines, ref


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script", help="forecast.py or forecast.ipynb")
    ap.add_argument("--cuts", type=int, default=2, help="number of cut days (each one is an extra run)")
    ap.add_argument("--timeout", type=int, default=1800, help="maximum seconds per run")
    ap.add_argument("--data", default=HERE, help="folder with the data files (default: the folder of this file)")
    ap.add_argument("--seed", type=int, default=None, help="seed for choosing the cut days")
    a = ap.parse_args()
    passed, lines, _ = check(a.script, a.data, a.cuts, a.timeout, seed=a.seed)
    print("\n".join(lines))
    sys.exit(0 if passed else 1)
