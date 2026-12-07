import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import brentq, curve_fit
import math
import io, re, os, json, zipfile, datetime, requests

def ytm(notional, interest_rate, term, market_price, freq):
    dirty = market_price + accrued(notional, interest_rate, term, freq)   # quotes are clean, price() is dirty
    return brentq(lambda r: price(notional, interest_rate, term, r, freq) - dirty, -0.99, 1.0)   # decimal, not %

def price(notional, interest_rate, term, ytm, freq):
    interest = notional * (interest_rate / 100) / freq
    n = term * freq
    periods = math.ceil(n)
    w = n - (periods - 1)                     # periods until the next coupon, 0 < w <= 1
    df = 1 + ytm / freq
    pv_interest = sum(interest / (df**(t-1+w)) for t in range(1, periods + 1))
    pv_principal = notional / df**n           # principal is paid with the last coupon
    return pv_interest + pv_principal         # dirty price (includes accrued interest)

def accrued(notional, interest_rate, term, freq):
    n = term * freq
    return notional * (interest_rate / 100) / freq * (math.ceil(n) - n)

def Build_curve(bonds, notional=100, freq=2):
    rows = []
    for bond in bonds:
        y = ytm(notional, bond["interest"], bond["term"], bond["price"], freq)
        rows.append({"term":bond["term"], "ytm": y*100 })
    return pd.DataFrame(rows).sort_values("term").reset_index(drop=True)



def DV01(notional, interest_rate, term, ytm, freq, bump=0.00005):
    down = price(notional, interest_rate, term, ytm-bump, freq)
    up = price(notional, interest_rate, term, ytm+bump, freq)
    return down-up
    


#https://en.wikipedia.org/wiki/Fixed-income_attribution#Modeling_the_yield_curve
def NelsonSiegelSvensson(maturity, tau, tau_2, beta_0, beta_1, beta_2, beta_3):
    NSS_model = (beta_0 + beta_1*(1-np.exp(-maturity/tau))/(maturity/tau) 
    + beta_2*((1-np.exp(-maturity/tau))/(maturity/tau)-np.exp(-maturity/tau))
    + beta_3*((1-np.exp(-maturity/tau_2))/(maturity/tau_2)-np.exp(-maturity/tau_2)))
    return NSS_model


def fit_NelsonSiegelSvensson(curve):
    maturity = curve["term"].values
    yields = curve["ytm"].values
    variables = [2, 15, 5.5, -1.5, 1, 1]
    bounds = ([0.1,  0.1, -20, -20, -20, -20],
        [10.0, 40.0, 20,  20,  20,  20])
    params, _ = curve_fit(
        NelsonSiegelSvensson, maturity, yields,
        p0=variables, bounds=bounds, maxfev=10000
    )

    fitted = NelsonSiegelSvensson(maturity, *params)
    residuals = yields - fitted
    SS_residuals = np.sum(residuals**2)
    SS_tot = np.sum((yields -np.mean(yields))**2)
    R_squared = 1- SS_residuals/SS_tot
    rmse_bp = np.sqrt(np.mean(residuals**2)) * 100
    return params, R_squared, rmse_bp


def Yield_Curve(curve, params, R_squared, rmse_bp):
    plt.plot(curve["term"], curve["ytm"], marker='.', linestyle='none',
             label="Gilts")
    
    m_smooth = np.linspace(curve["term"].min(), curve["term"].max(), 300)
 
    plt.plot(m_smooth, NelsonSiegelSvensson(m_smooth, *params),
                label="Nelson-Siegel-Svensson")

    plt.xlabel("Years to Maturity")
    plt.ylabel("Yield to Maturity (%)")
    plt.title("Gilt Yield Curve")
    plt.legend(loc="lower right")
    plt.text(0.97, 0.18, f"$R^2$ = {R_squared:.4f}\nRMSE = {rmse_bp:.1f}bp",
             transform=plt.gca().transAxes, ha="right", va="bottom",
             bbox=dict(facecolor="white", alpha=0.7, edgecolor="lightgrey"))
    plt.grid(True)
    plt.show()


def price_from_curve(notional, interest_rate, term, tenors, spot, freq=2):
    # discount each cash flow at the spot rate for its date, linear between tenors (BoE spot rates: % continuously compounded)
    if term <= 0:
        raise ValueError(f"term is {term:g} years: the bond has matured")
    periods = math.ceil(term * freq)
    times = term - np.arange(periods)[::-1] / freq
    dfs = np.exp(-np.interp(times, tenors, spot) / 100 * times)
    interest = notional * (interest_rate / 100) / freq
    return interest * dfs.sum() + notional * dfs[-1]


def curve_ytm(curve, interest_rate, term, freq=2):
    # price the bond off each day's curve, then solve for the YTM of that price. term: years, or a Series of years by date
    tenors = curve.columns.to_numpy(dtype=float)
    terms = pd.Series(term, index=curve.index)
    rows = []
    for T, spot in zip(terms, curve.to_numpy(dtype=float)):
        if T <= 0:
            rows.append({"term": T})    # matured: price and YTM left blank
            continue
        dirty = price_from_curve(100, interest_rate, T, tenors, spot, freq)
        clean = dirty - accrued(100, interest_rate, T, freq)
        rows.append({"term": T, "price": dirty, "clean": clean, "ytm": ytm(100, interest_rate, T, clean, freq)})
    return pd.DataFrame(rows, index=curve.index, columns=["term", "price", "clean", "ytm"])


# Gilts priced by date, following the DMO's conventions: coupons on the real coupon dates, actual/actual accrued
# interest, and the ex-dividend period. Prices and coupons are per 100 nominal.

def coupon_dates(start, maturity, freq=2):
    # coupon dates from the last one on or before `start` up to maturity, counted back from maturity
    step = 12 // freq
    k = 0
    while maturity - pd.DateOffset(months=step * k) > start:
        k += 1
    return pd.DatetimeIndex([maturity - pd.DateOffset(months=step * j) for j in range(k, -1, -1)])


def ex_div_date(coupon_date, holidays=()):
    # gilts go ex-dividend 7 UK business days before a coupon is paid (a coupon due on a weekend or holiday is paid
    # the next business day). Buyers settling on or after the ex-dividend date don't get that coupon
    days = np.busday_offset(np.asarray(coupon_date, dtype="datetime64[D]"), -7, roll="forward",
                            holidays=np.asarray(holidays, dtype="datetime64[D]"))
    return pd.DatetimeIndex(days) if days.ndim else pd.Timestamp(days)


def _gilt_flows(coupon, dates, ex_divs, settle, freq):
    # cash flows still due to a buyer settling on `settle`, from the coupon dates and their ex-dividend dates
    if settle >= ex_divs[-1]:
        return None                                    # matured, or in the final ex-dividend period
    i = dates.searchsorted(settle, side="right")       # dates[i - 1] <= settle < dates[i]
    s, r = (dates[i] - dates[i - 1]).days, (dates[i] - settle).days
    flows = np.full(len(dates) - i, coupon / freq)
    flows[-1] += 100
    ex = bool(settle >= ex_divs[i])
    if ex:
        flows[0] -= coupon / freq                      # the next coupon goes to the seller
    accrued = coupon / freq * ((s - r) / s - ex)       # days since the last coupon / days in the period; negative when ex
    return dates[i:], flows, accrued, r / s, ex


def _value(flows, first, ytm, freq):
    # flows discounted at (1 + ytm / freq) per coupon period, the first one `first` of a period away. ytm: number or array
    v = 1 / (1 + np.asarray(ytm, dtype=float)[..., None] / freq)
    return (flows * v ** (first + np.arange(len(flows)))).sum(axis=-1)


def gilt_price(coupon, maturity, settle, ytm, freq=2, holidays=()):
    # dirty price from a yield (DMO price/yield formula). ytm can be one number or an array; NaN once matured
    settle, maturity = pd.Timestamp(settle), pd.Timestamp(maturity)
    dates = coupon_dates(settle, maturity, freq)
    flows = _gilt_flows(coupon, dates, ex_div_date(dates, holidays), settle, freq)
    if flows is None:
        return np.full(np.shape(ytm), np.nan) if np.ndim(ytm) else np.nan
    p = _value(flows[1], flows[3], ytm, freq)
    return float(p) if p.ndim == 0 else p


def gilt_dv01(notional, coupon, maturity, settle, ytm, freq=2, holidays=(), bump=0.00005):
    # like DV01, with the gilt priced by date: £ gain on `notional` for a 1bp fall in yield
    down, up = gilt_price(coupon, maturity, settle, [ytm - bump, ytm + bump], freq, holidays)
    return notional / 100 * (down - up)


def gilt_from_curve(curve, coupon, maturity, freq=2, holidays=()):
    # each day: discount the cash flows at that day's spot rates (BoE: % continuously compounded, linear between
    # tenors), then solve for the YTM of that price. Blank once matured.
    # coupons: coupons the holder has earned since the first day, counted on each ex-dividend date
    maturity = pd.Timestamp(maturity)
    tenors = curve.columns.to_numpy(dtype=float)
    dates = coupon_dates(curve.index[0], maturity, freq)
    ex_divs = ex_div_date(dates, holidays)
    rows = []
    for day, spot in zip(curve.index, curve.to_numpy(dtype=float)):
        sched = _gilt_flows(coupon, dates, ex_divs, day, freq)
        if sched is None:
            rows.append({})
            continue
        pay, flows, accrued, first, ex = sched
        times = (pay - day).days.to_numpy() / 365.25
        dirty = float(np.sum(flows * np.exp(-np.interp(times, tenors, spot) / 100 * times)))
        y = brentq(lambda r: _value(flows, first, r, freq) - dirty, -0.99, 1.0)
        rows.append({"price": dirty, "clean": dirty - accrued, "accrued": accrued, "ytm": y, "ex_div": ex})
    out = pd.DataFrame(rows, index=curve.index, columns=["price", "clean", "accrued", "ytm", "ex_div"])
    earned = ex_divs.searchsorted(curve.index, side="right") - ex_divs.searchsorted(curve.index[0], side="right")
    out["coupons"] = coupon / freq * earned
    return out


BOE_CURVES = "https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/"
BROWSER = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}   # BoE returns 403 to python-requests

def read_boe_sheet(xlsx, sheet="4. spot curve"):
    raw = pd.read_excel(io.BytesIO(xlsx), sheet_name=sheet, header=None)
    tenors = raw[raw[0] == "years:"].iloc[0, 1:].astype(float).to_numpy()
    is_date = raw[0].map(lambda v: isinstance(v, datetime.datetime))
    data = raw.loc[is_date, 1:].apply(pd.to_numeric, errors="coerce")
    data.index, data.columns = pd.DatetimeIndex(raw.loc[is_date, 0], name="date"), tenors
    return data


def download_or_copy(download, copy, save, load, what):
    # download fresh data and save a copy in the file `copy`; if the download fails, use the saved copy instead
    try:
        data = download()
    except (requests.RequestException, ValueError, zipfile.BadZipFile) as err:
        if not copy or not os.path.exists(copy):
            raise
        print(f"{what}: download failed ({type(err).__name__}: {err}). Using the copy saved in {copy}.")
        return load(copy)
    if copy:
        save(data, copy)
    return data


def load_boe_spot_curve(first_year=2016, copy=None):
    # daily BoE nominal spot curve, 0.5y to 40y in half-year steps: archive files plus the current month
    def download():
        frames = []
        for archive in ["glcnominalddata.zip", "latest-yield-curve-data.zip"]:
            r = requests.get(BOE_CURVES + archive, headers=BROWSER, timeout=120)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                for name in z.namelist():
                    span = re.search(r"GLC Nominal daily data_\d{4} to (\d{4}|present)", name)
                    if (span and (span.group(1) == "present" or int(span.group(1)) >= first_year)
                            or name.startswith("GLC Nominal daily data current month")):
                        frames.append(read_boe_sheet(z.read(name)))
        spot = pd.concat(frames).sort_index()
        spot = spot[~spot.index.duplicated(keep="last")]
        return spot[spot.index.year >= first_year]

    def load(path):
        spot = pd.read_csv(path, index_col=0, parse_dates=True)
        spot.columns = spot.columns.astype(float)
        return spot[spot.index.year >= first_year]

    return download_or_copy(download, copy, lambda spot, path: spot.to_csv(path, index_label="date"), load,
                            "BoE spot curve")


IADB = "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp"

def load_iadb_series(code, start="01/Jan/1963", copy=None):
    # one daily series from the BoE statistical database, e.g. IUDSNPY. The database starts in 1963
    def download():
        params = {"csv.x": "yes", "Datefrom": start, "Dateto": "now", "SeriesCodes": code,
                  "CSVF": "TN", "UsingCodes": "Y", "VPD": "Y", "VFD": "N"}
        r = requests.get(IADB, params=params, headers=BROWSER, timeout=60)
        r.raise_for_status()
        if "csv" not in r.headers.get("Content-Type", ""):
            raise ValueError(f"BoE database sent no CSV for {code}; check the series code and start date")
        data = pd.read_csv(io.StringIO(r.text))
        return pd.Series(data[code].to_numpy(), index=pd.to_datetime(data["DATE"], format="%d %b %Y"), name=code).sort_index()

    def save(series, path):    # newest first with a DATE column, like a CSV saved from the BoE website
        series.sort_index(ascending=False).to_csv(path, index_label="DATE", date_format="%d %b %Y")

    def load(path):
        data = pd.read_csv(path)
        try:
            dates = pd.to_datetime(data.iloc[:, 0], format="%d %b %Y")
        except ValueError:                                             # older copies have 2-digit years
            dates = pd.to_datetime(data.iloc[:, 0], format="%d %b %y")
        return pd.Series(data.iloc[:, 1].to_numpy(), index=dates.rename("DATE"), name=code).sort_index()

    return download_or_copy(download, copy, save, load, code)


GOV_UK_HOLIDAYS = "https://www.gov.uk/bank-holidays.json"

def load_bank_holidays(copy=None):
    # England and Wales bank holidays from gov.uk (the list only covers recent years)
    def download():
        r = requests.get(GOV_UK_HOLIDAYS, timeout=30)
        r.raise_for_status()
        return r.json()

    def save(data, path):
        with open(path, "w") as f:
            json.dump(data, f)

    def load(path):
        with open(path) as f:
            return json.load(f)

    data = download_or_copy(download, copy, save, load, "Bank holidays")
    return pd.DatetimeIndex([e["date"] for e in data["england-and-wales"]["events"]])


def find_spikes(data, z=5, window=60):
    # a spike jumps by more than z rolling standard deviations and reverses most of it the next day
    chg = data.diff()
    vol = chg.rolling(window, min_periods=20).std().shift(1)
    move = np.minimum(chg.abs(), chg.shift(-1).abs())
    return (chg * chg.shift(-1) < 0) & (move > z * vol) & ((data.shift(-1) - data.shift(1)).abs() < 0.5 * move)


def hist_var(pnl, conf=0.99):
    # every day weighted the same: the k-th worst loss, e.g. at 99% the 3rd worst of 260 days or the 6th worst of 520
    return ew_var(pnl, conf, lam=1.0)


def ew_var(pnl, conf=0.99, lam=0.99):
    # historical VaR with exponentially decaying weights: newest day weight 1, the day before lam, then lam**2, ...
    # VaR is the loss on the day where that day and the days worse than it first make up 1 - conf of the weight
    pnl = np.asarray(pnl, dtype=float)
    if np.isnan(pnl).any():
        return np.nan                     # a gap in the P&L gives no VaR (np.percentile did the same)
    weights = lam ** np.arange(len(pnl))[::-1]
    order = np.argsort(pnl)
    cum = np.cumsum(weights[order]) / weights.sum()
    return -pnl[order][np.searchsorted(cum, (1 - conf) * (1 - 1e-9))]    # allowance for rounding: 5 of 500 days is 1%


def rolling_var(pnl, window, method="hist", conf=0.99, lam=0.99):
    # VaR of every window of `window` days, dated by the window's last day. "hist" is ew_var with every day weighted the same
    if method == "hist":
        lam = 1.0
    return pnl.rolling(window).apply(ew_var, raw=True, args=(conf, lam))

