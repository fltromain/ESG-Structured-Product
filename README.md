# Structuring an ESG Note End-to-End: Phoenix Autocall on a Climate Index
 
Personal structuring project built end-to-end, from Monte Carlo pricing to a professional term sheet, the way it would be done on a structuring desk.
 
**Educational document: the issuer is fictitious, no securities are offered, and no market data is used. All market parameters are explicit assumptions.**
 
## The product
 
5-year EUR Phoenix Autocallable Note on the MSCI Europe Climate Paris Aligned Index (a Paris-Aligned Benchmark under EU regulation: minimum 50% carbon intensity reduction and a 7% annual self-decarbonisation trajectory).
 
| Feature | Value |
|---|---|
| Maturity | 5 years, 20 quarterly observations |
| Autocall | 100% of initial level, from observation 4 onward (1-year no-call period) |
| Conditional coupon | 1.55% per quarter (6.20% p.a.), 70% barrier, memory effect |
| Capital protection | European barrier at 60%, observed at maturity only |
| ESG feature | Green Funding Note: net proceeds allocated to a green loan portfolio (framework aligned with ICMA GBP), underlying PAB index consistent with the funding leg |
 
## What's in the project
 
- `pricer.py`: Black-Scholes Monte Carlo pricing engine (800,000 antithetic paths, exact sampling at observation dates). The price is decomposed into a capital leg K and a coupon annuity A, which makes solving for the fair coupon linear: PV(c) = K + c x A. Greeks via bump-and-revalue with common random numbers.
- `backtest.py`: backtest of the structure on a synthetic regime-switching history (calm / crisis regimes, Student-t innovations), rolling monthly issuance over 30 years. Generates the charts.
- `term_sheet.py`: generates the 2-page term sheet PDF (ReportLab), in desk format: indicative terms, mechanism, ESG section, fees, illustrative scenarios, analytics, key risk factors.
- `simulator.html`: standalone interactive simulator (single file, no dependencies). In-browser Monte Carlo, adjustable parameters, a quarterly observation ladder visualizing coupon / memory / autocall outcomes.
## Key results (assumptions: r = 2.30%, q = 3.20%, vol = 19%, funding spread = 90 bps)
 
| Metric | Value |
|---|---|
| Fair coupon (fees included) | 1.536% per quarter, marketed at 1.55% |
| Model value at marketed coupon | 98.50% (total margin 1.50%) |
| Probability of autocall | 72% (44% at the first observation date) |
| Expected life | 2.4 years |
| Risk-neutral probability of capital loss | 13.2%, average loss of 53% when it occurs |
| Greeks (per 100 notional) | delta +0.29, vega -0.76 per vol point, rho -0.09 per 10 bps |
 
The product is structurally short volatility (an investor-sold down-and-in put) and short issuer credit: sensitivity to the funding spread (-0.21 per 10 bps) exceeds the rho.
 
**Cross-validation**: the JavaScript engine of the simulator, implemented independently, reproduces the Python results to Monte Carlo precision (98.51% vs 98.50%, P(autocall) 72.4% vs 72.1%).
 
## Backtest (synthetic history, methodology demonstration)
 
Across 300 rolling monthly issuance cohorts: 55% early autocall, median life 1.75 years, median annualized return +6.1%, but 24% of cohorts end in a capital loss, with a worst case of -31% annualized. Cohorts overlap: losses cluster around crisis episodes, illustrating a classic limitation of autocallable backtests (cohort outcomes are not independent).
 
To plug in real history, replace `synthetic_history()` with an actual monthly price series (same interface).
 
## Assumed limitations and possible extensions
 
- Constant-volatility Black-Scholes: a Phoenix is sensitive to skew (the down-and-in put lives in the low strikes). Natural extension: local volatility (Dupire) or Heston.
- Funding spread handled as a uniform discounting haircut, no default model.
- Backtest run on synthetic data, to be replaced with Bloomberg history of the actual underlying.
- Continuous dividend yield, no discrete dividends.
## Running the project
 
```bash
pip install numpy matplotlib reportlab
python backtest.py     # backtest + charts in charts/
python pricer.py       # pricing, fair coupon, Greeks
python term_sheet.py   # generates term_sheet_phoenix_climate.pdf
```
 
The simulator opens directly in a browser, no server required.
