# Gilt Risk Analytics

A Jupyter notebook that prices UK government bonds (gilts), fits a yield curve and measures interest-rate risk, using Bank of England data.

## What's in the notebook

1. **Yield to maturity (YTM) of a single bond:** solves for the YTM from a clean price, allowing for part of a coupon period, then compares effective annual rates for different compounding frequencies.
2. **Gilt yield curve:** YTMs of 26 conventional gilts, with a Nelson-Siegel-Svensson curve fitted through them.
3. **Revaluation ladder:** reprices a bond for yield shocks from −300bp to +300bp and compares the result with DV01 (the price change for a 1bp move in yield) × shock, which shows the effect of convexity.
4. **Value at risk (VaR), stressed VaR and risk-weighted assets (RWA):** £10m of a 5-year gilt against daily moves in the Bank of England's 5-year par gilt yield since 1993. Covers historical VaR over 260 and 520 days, an exponentially weighted VaR, 10-day VaR two ways, stressed VaR and RWA.
5. **Bank of England spot curve:** the daily nominal zero-coupon curve since 2016, checked for bank holidays, gaps and spikes.
6. **Six gilts priced off the curve:** priced by date using the UK Debt Management Office's conventions (actual coupon dates, actual/actual accrued interest and ex-dividend periods), with two years of P&L split into clean price change and carry.
7. **A 3 long / 3 short book:** parallel yield shocks, DV01 by bond, and VaR, stressed VaR and RWA for the whole book.

## Files

- `Bond.ipynb`: the notebook, saved with its outputs
- `Bond_Functions.py`: the pricing, data download and VaR functions the notebook uses
- `requirements.txt`: the Python packages needed

## Data

Each run downloads the latest data and saves a copy next to the notebook (`BoE_spot_curve.csv`, `IUDSNPY.csv`, `bank_holidays.json`). The copy is used instead if a site can't be reached.

- [Bank of England yield curves](https://www.bankofengland.co.uk/statistics/yield-curves): daily nominal spot curve
- [Bank of England database](https://www.bankofengland.co.uk/boeapps/database/): series IUDSNPY, the 5-year nominal par gilt yield
- [GOV.UK bank holidays](https://www.gov.uk/bank-holidays): England and Wales

## Running it

Install the packages with `pip install -r requirements.txt`, then run all cells in `Bond.ipynb`.

