"""Helper functions for the day-ahead spot price forecasting assignment.

The forecast for day D+1 (the target day) is launched on day D, before the gate closure of the day-ahead
market. Information available at that time:

  * spot_price             : known for all the hours of day D and before (the prices of D were published on D-1)
  * observed_* variables   : known for all the hours of day D-1 and before (day D is not complete yet)
  * forecasts / schedules  : known up to D+1 23:00 UTC (forecast_*, *_nwp, import/export capacity,
                             unavailable_gen_capacity), i.e. for the whole target day, not beyond
  * calendar (time, holiday_pt, holiday_es): always known

In terms of lags of the same hour: price lag >= 1 day (24 h); observed lag >= 2 days (48 h).

Useful functions
  load_all()                    training + test data in one hourly table (NaN = missing)
  price_lag(data, k)            price of the same hour k days before (k >= 1)
  observed_lag(data, col, k)    observed_* variable of the same hour k days before (k >= 2)
  daily_stats(data, col, k)     mean/min/max of the day k days before the target day (k >= 1 price, k >= 2 observed_*)
  information_set(data, day)    copy of the data with only what is known when the forecast of target `day` is launched
  naive_forecast(data)          benchmark B0;  b1_forecast(train, data): benchmark B1
  residual_quantiles(...)       Q10/Q90 from the empirical distribution of past errors
  metrics(...)                  MSE, RMSE, MAE, bias, quantile score, coverage and width of [Q10, Q90]
  write_submission(...)         writes <student_number>_forecast.csv in the required format
"""
import numpy as np
import pandas as pd

FMT = "%d/%m/%Y %H:%M"
MISSING = -99999
PRICE = "spot_price"
FORECAST_COLS = ["forecast_load", "forecast_pv", "forecast_wind_on", "forecast_wind_off",
                 "precipitation_nwp", "temperature_nwp", "wind_speed_nwp",
                 "import_capacity", "export_capacity", "unavailable_gen_capacity"]
PRICE_MIN_LAG = 1        # days before the target day D+1: prices known up to the end of D
OBS_MIN_LAG = 2          # observed values known up to the end of D-1
QUANTILES = (0.1, 0.9)


# ------------------------------------------------------------------ data
def observed_cols(columns):
    return [c for c in columns if c.startswith("observed_")]


def load_dataset(path, missing_as_nan=True):
    """Read a dataset file (';'-separated, dd/mm/yyyy hh:mm UTC), indexed by timestamp_utc."""
    df = pd.read_csv(path, sep=";")
    df.index = pd.to_datetime(df.pop("timestamp_utc"), format=FMT)
    df.index.name = "timestamp_utc"
    return df.replace(MISSING, np.nan) if missing_as_nan else df


def load_all(train_path="Price_dataset_train.csv", test_path="Price_dataset_test.csv"):
    """Training data, test data and both in one continuous hourly table."""
    tr, te = load_dataset(train_path), load_dataset(test_path)
    return tr, te, pd.concat([tr, te]).sort_index()


# ------------------------------------------------------------------ information set
def cutoffs(day):
    """Last known timestamps for the forecast of target `day` (00:00 UTC of the target day D+1)."""
    day = pd.Timestamp(day).normalize()
    return dict(price=day - pd.Timedelta(days=PRICE_MIN_LAG - 1, hours=1),      # D 23:00 (launch day)
                observed=day - pd.Timedelta(days=OBS_MIN_LAG - 1, hours=1),     # D-1 23:00
                forecast=day + pd.Timedelta(hours=23))                          # D+1 23:00 (target day)
#Timedelta devolve a duração entre duas datas

def information_set(data, day):
    """Copy of `data` with only the information known when the forecast of target `day` (D+1) is launched on
    day D: rows after D+1 23:00 removed; prices after D 23:00 and observed values after D-1 23:00 set to NaN.
    Useful for models that are re-estimated every day with a loop over the days."""
    c = cutoffs(day)
    info = data.loc[:c["forecast"]].copy()
    info.loc[info.index > c["price"], PRICE] = np.nan
    info.loc[info.index > c["observed"], observed_cols(info.columns)] = np.nan
    return info


def price_lag(data, k):
    """Price of the same hour k days before (k >= 1)."""
    if k < PRICE_MIN_LAG:
        raise ValueError("k must be >= 1: the prices of the target day are not known")
    return data[PRICE].shift(k, freq="D").reindex(data.index)


def observed_lag(data, col, k):
    """Observed variable `col` at the same hour k days before (k >= 2: the launch day D is not complete yet)."""
    if k < OBS_MIN_LAG:
        raise ValueError("k must be >= 2: the observed values of the launch day D are not known when the forecast is launched")
    return data[col].shift(k, freq="D").reindex(data.index)


def daily_stats(data, col=PRICE, k=1):
    """Mean, min and max of `col` on the day k days before the target day, repeated for every hour of the target day
    (k >= 1 for the price and the forecasts, k >= 2 for observed_* variables)."""
    if col.startswith("observed_") and k < OBS_MIN_LAG:
        raise ValueError("k must be >= 2 for observed variables")
    if k < 1:
        raise ValueError("k must be >= 1")
    s = data[col]
    g = s.groupby(s.index.normalize()).agg(["mean", "min", "max"])
    g.index = g.index + pd.Timedelta(days=k)
    out = g.reindex(data.index.normalize())
    out.index = data.index
    return out.add_prefix(f"{col}_d{k}_")


# ------------------------------------------------------------------ benchmarks
def naive_forecast(data):
    """B0: price of the same hour of the launch day D; if missing, the same hour of the previous days
    (up to 7 days back)."""
    out = price_lag(data, 1)
    for k in range(2, 8): #ou seja, até 7 dias atrás
        out = out.fillna(price_lag(data, k))
    return out.rename("B0")


def residual_load(data): #valores de potencia restante sem contando com a wind e PV
    return data["forecast_load"] - data["forecast_pv"] - data["forecast_wind_on"] - data["forecast_wind_off"]


def b1_forecast(train, data):
    """B1: linear regression of the price on B0 and on the forecast residual load, fitted on the training
    period (B0 where an input is missing). Returns the forecast for every hour of `data`."""
    X = pd.DataFrame({"b0": naive_forecast(data), "rl": residual_load(data)})
    y = data[PRICE]
    fit_rows = X.index.isin(train.index) & X.notna().all(axis=1).values & y.notna().values
    A = np.column_stack([np.ones(fit_rows.sum()), X[fit_rows].values])
    beta = np.linalg.lstsq(A, y[fit_rows].values, rcond=None)[0]
    pred = beta[0] + X.values @ beta[1:]
    return pd.Series(np.where(np.isnan(pred), X["b0"].values, pred), index=data.index, name="B1")


def residual_quantiles(y, pred, quantiles=QUANTILES):
    """Empirical quantiles of the errors y - pred (e.g., on the training period). Adding them to a point
    forecast gives a simple quantile forecast: Q = pred + quantile(y - pred)."""
    e = (pd.Series(y) - pd.Series(pred)).dropna()
    return {q: float(np.quantile(e, q)) for q in quantiles}


# ------------------------------------------------------------------ evaluation and submission
def pinball(y, q_pred, tau):
    """Pinball (quantile) loss of the tau-quantile forecast."""
    u = np.asarray(y, float) - np.asarray(q_pred, float)
    return np.maximum(tau * u, (tau - 1) * u) 
# consoante se é positivo ou negativo, retorna o valor
#podia ser um if else



def metrics(y, point, q10=None, q90=None, mse_ref=None):
    """Point metrics (MSE, RMSE, MAE, bias) and, if q10/q90 are given, the quantile score QS (mean pinball
    loss of Q10 and Q90), the coverage of [Q10, Q90] (ideal 80 %) and its mean width."""
    y = np.asarray(y, float)
    ok = ~np.isnan(y) & ~np.isnan(np.asarray(point, float))
    e = np.asarray(point, float)[ok] - y[ok]
    out = {"MSE": np.mean(e ** 2), "RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)), "bias": np.mean(e)}
    if mse_ref:
        out["skill_%"] = 100 * (1 - out["MSE"] / mse_ref)
    if q10 is not None and q90 is not None:
        lo, hi = np.asarray(q10, float)[ok], np.asarray(q90, float)[ok]
        out["QS"] = np.mean((pinball(y[ok], lo, 0.1) + pinball(y[ok], hi, 0.9)) / 2)
        out["coverage_%"] = 100 * np.mean((y[ok] >= lo) & (y[ok] <= hi))
        out["width"] = np.mean(hi - lo)
    return out


def write_submission(student_number, index, point, q10, q90, folder="."):
    """Write <student_number>_forecast.csv with the columns timestamp_utc;price_q10;price_forecast;price_q90."""
    sub = pd.DataFrame({"timestamp_utc": pd.DatetimeIndex(index).strftime(FMT),
                        "price_q10": np.round(np.asarray(q10, float), 3),
                        "price_forecast": np.round(np.asarray(point, float), 3),
                        "price_q90": np.round(np.asarray(q90, float), 3)})
    path = f"{folder}/{student_number}_forecast.csv"
    sub.to_csv(path, sep=";", index=False)
    return path


# colours used in the example notebook (same palette as the other assignments)
COLORS = {"observed": "#3c3c3c", "accent": "#a31500",
          "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]}
