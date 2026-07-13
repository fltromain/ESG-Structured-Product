"""
Backtest of the Phoenix autocall on a SYNTHETIC index history + charts.

IMPORTANT: no market data is used here. A 30-year monthly history is generated
with Student-t innovations calibrated to plausible European equity statistics
(price-return drift 4% p.a., volatility 18% p.a., fat tails t(5)). The goal is
to demonstrate the backtesting METHODOLOGY; at a desk, plug Bloomberg history
of the actual underlying instead (same interface: a monthly price series).

Also produces the charts used in the term sheet and README.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pricer import PARAMS, simulate_fixings, price_legs, solve_coupon

NAVY = "#1b2a4a"
STEEL = "#5b7395"
LIGHT = "#c9d4e3"
RED = "#8c2f2f"
GREEN = "#2f6b4f"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.7,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.5,
    "figure.dpi": 150,
})


# ----------------------------------------------------------------------------
# Synthetic history + product outcome evaluator
# ----------------------------------------------------------------------------
def synthetic_history(years=30, seed=11):
    """Two-regime (calm / crisis) monthly series with Student-t innovations.
    Calibrated to plausible European equity price-return statistics, including
    realistic bear markets. Methodology demo only; replace with real history."""
    rng = np.random.default_rng(seed)
    n = years * 12
    # regime params (annualized): calm vs crisis
    mu = {0: 0.08, 1: -0.28}
    vol = {0: 0.13, 1: 0.31}
    p_switch = {0: 0.025, 1: 0.10}   # monthly transition probabilities
    nu = 5.0
    state, rets = 0, np.empty(n)
    for i in range(n):
        t = rng.standard_t(nu) / np.sqrt(nu / (nu - 2))
        rets[i] = (mu[state] - 0.5 * vol[state]**2) / 12 \
                  + vol[state] * np.sqrt(1 / 12) * t
        if rng.random() < p_switch[state]:
            state = 1 - state
    return 100.0 * np.exp(np.cumsum(rets))


def product_outcome(series, start, coupon, p):
    """Evaluate the note on a monthly series starting at index `start`.
    Returns (life_years, total_cash_per_100, annualized_return, capital_lost)."""
    s0 = series[start]
    obs_idx = start + 3 * np.arange(1, p["n_obs"] + 1)   # quarterly = every 3 months
    if obs_idx[-1] >= len(series):
        return None
    lvl = series[obs_idx] / s0
    paid = 0
    cash = 0.0
    for i in range(p["n_obs"]):
        if lvl[i] >= p["cpn_barrier"]:
            cash += ((i + 1) - paid) * coupon
            paid = i + 1
        if i + 1 >= p["first_call"] and lvl[i] >= p["ac_barrier"] and i < p["n_obs"] - 1:
            life = (i + 1) * 0.25
            total = 100.0 + cash
            return life, total, (total / 100.0) ** (1 / life) - 1, False
    lf = lvl[-1]
    life = p["T"]
    capital = 100.0 if lf >= p["prot_barrier"] else 100.0 * lf
    if lf < p["cpn_barrier"]:
        cash = cash  # memory coupons lost at maturity below coupon barrier
    total = capital + cash
    return life, total, (total / 100.0) ** (1 / life) - 1, lf < p["prot_barrier"]


def run_backtest(coupon, p):
    series = synthetic_history()
    results = []
    start = 0
    while True:
        out = product_outcome(series, start, coupon, p)
        if out is None:
            break
        results.append(out)
        start += 1
    life = np.array([r[0] for r in results])
    ann = np.array([r[2] for r in results])
    lost = np.array([r[3] for r in results])
    return series, life, ann, lost


# ----------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------
def chart_payoff(coupon, p, path="charts/payoff.png"):
    x = np.linspace(20, 160, 800)
    capital = np.where(x >= p["prot_barrier"] * 100, 100.0, x)
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.plot(x, capital, color=NAVY, lw=2.2,
            label="Capital redemption at maturity")
    ax.plot(x, x, color="#999999", lw=1.0, ls="--", label="Direct index investment")
    ax.axvline(p["prot_barrier"] * 100, color=RED, lw=1.0, ls=":")
    ax.axvline(p["cpn_barrier"] * 100, color=STEEL, lw=1.0, ls=":")
    ax.text(p["prot_barrier"] * 100 + 1, 30, "Protection barrier 60%",
            color=RED, fontsize=7.5, rotation=90, va="bottom")
    ax.text(p["cpn_barrier"] * 100 + 1, 30, "Coupon barrier 70%",
            color=STEEL, fontsize=7.5, rotation=90, va="bottom")
    ax.fill_betweenx([0, 165], p["cpn_barrier"] * 100, 165, color=GREEN, alpha=0.05)
    ax.set_xlabel("Final index level (% of initial)")
    ax.set_ylabel("Redemption (% of notional)")
    ax.set_xlim(20, 160); ax.set_ylim(0, 165)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title("Redemption profile at maturity (capital leg, coupons excluded)",
                 fontsize=9, color=NAVY)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def chart_autocall(legs, p, path="charts/autocall.png"):
    prob = legs["ac_prob"] * 100
    q = np.arange(1, p["n_obs"] + 1)
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.bar(q, prob, color=NAVY, width=0.7, label="P(autocall at obs.)")
    ax2 = ax.twinx()
    ax2.plot(q, np.cumsum(prob), color=RED, lw=1.6, marker="o", ms=2.5,
             label="Cumulative")
    ax2.set_ylim(0, 100); ax2.grid(False)
    ax.set_xlabel("Quarterly observation"); ax.set_ylabel("Probability (%)")
    ax2.set_ylabel("Cumulative (%)", color=RED)
    ax.set_title("Autocall probability by observation date (risk-neutral MC)",
                 fontsize=9, color=NAVY)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.5, loc="center right")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def chart_scenarios(coupon, p, path="charts/scenarios.png"):
    """Three illustrative quarterly paths: favorable / neutral / adverse."""
    t = np.arange(0, p["n_obs"] + 1) * 0.25
    def mkpath(drift, seed):
        z = np.random.default_rng(seed).standard_normal(p["n_obs"])
        incr = drift / 4 + 0.16 * 0.5 * z
        return 100 * np.exp(np.concatenate([[0], np.cumsum(incr)]))
    fav = mkpath(0.10, 21)
    # truncate scenario A at its autocall date (note redeems, path stops)
    call_i = next(i for i in range(p["first_call"], p["n_obs"])
                  if fav[i] >= 100 * p["ac_barrier"])
    neu = mkpath(-0.02, 51)   # ends between 70% and 100%: coupons + capital
    adv = mkpath(-0.16, 14)   # ends below 60%: capital loss
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.plot(t[:call_i + 1], fav[:call_i + 1], color=GREEN, lw=1.8,
            label="Scenario A: autocall year 1 (100% + coupons)")
    ax.plot(t[call_i], fav[call_i], "o", color=GREEN, ms=5)
    ax.plot(t, neu, color=STEEL, lw=1.8,
            label="Scenario B: all coupons + 100% capital at maturity")
    ax.plot(t, adv, color=RED, lw=1.8, label="Scenario C: capital loss at maturity")
    ax.axhline(100, color="#888888", lw=0.8)
    ax.axhline(70, color=STEEL, lw=1.0, ls=":")
    ax.axhline(60, color=RED, lw=1.0, ls=":")
    ax.text(5.02, 100, "Autocall 100%", fontsize=7, va="center")
    ax.text(5.02, 70, "Coupon 70%", fontsize=7, va="center", color=STEEL)
    ax.text(5.02, 60, "Protection 60%", fontsize=7, va="center", color=RED)
    ax.set_xlabel("Years"); ax.set_ylabel("Index level (% of initial)")
    ax.set_xlim(0, 6.3); ax.set_title("Illustrative scenarios (simulated paths)",
                                      fontsize=9, color=NAVY)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def chart_backtest(ann, lost, path="charts/backtest.png"):
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.hist(ann[~lost] * 100, bins=40, color=NAVY, alpha=0.9,
            label="No capital loss")
    ax.hist(ann[lost] * 100, bins=40, color=RED, alpha=0.9, label="Capital loss")
    ax.set_xlabel("Annualized return of the note (%)")
    ax.set_ylabel("Number of issuance cohorts")
    ax.set_title("Backtest on synthetic history: rolling monthly issuance (30y)",
                 fontsize=9, color=NAVY)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    p = PARAMS
    fix = simulate_fixings(800_000, p)
    legs = price_legs(fix, p)
    c = round(solve_coupon(legs, p) / 0.05) * 0.05

    series, life, ann, lost = run_backtest(c, p)
    print(f"Backtest cohorts        : {len(life)}")
    print(f"% autocalled early      : {(life < p['T']).mean()*100:.1f}%")
    print(f"Median life             : {np.median(life):.2f}y")
    print(f"Mean annualized return  : {ann.mean()*100:.2f}%")
    print(f"Median annualized return: {np.median(ann)*100:.2f}%")
    print(f"% cohorts with cap loss : {lost.mean()*100:.2f}%")
    print(f"Worst annualized return : {ann.min()*100:.2f}%")

    chart_payoff(c, p)
    chart_autocall(legs, p)
    chart_scenarios(c, p)
    chart_backtest(ann, lost)
    print("charts saved.")
