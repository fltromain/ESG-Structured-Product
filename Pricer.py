"""
Phoenix Autocall on MSCI Europe Climate Paris Aligned Index (price return proxy)
Monte Carlo pricer under Black-Scholes (GBM), exact sampling at quarterly fixings.

Product (educational, fictitious issuance):
- Maturity 5Y, 20 quarterly observation dates
- Autocall trigger: 100% of initial level, observed from obs #4 (1Y no-call)
- Conditional coupon c per quarter if index >= 70% of initial (memory effect)
- At maturity: capital 100% if final >= 60% (European barrier), else final/initial
- Coupons at maturity paid only if final >= 70% (with memory)

Structuring economics:
- Payoff PV is linear in the coupon: PV(c) = K + c * A
  where K = PV of the capital leg and A = PV of expected discounted coupon units.
- We solve c so that PV = issue price - total fees (reoffer), i.e. the note is
  issued at 100% with embedded distribution fee + structuring margin.

All market parameters are ASSUMPTIONS chosen to be realistic for EUR mid-2026,
they are inputs, not market data.
"""

import numpy as np

# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
PARAMS = dict(
    S0=100.0,           # initial index level (normalized)
    r=0.023,            # EUR risk-free (5Y swap zone, assumption)
    q=0.032,            # dividend yield of the index (price-return underlying)
    sigma=0.19,         # implied volatility assumption (5Y, ~ATM-70% zone)
    fund_spread=0.009,  # issuer funding / credit spread (discounting of the note)
    T=5.0,
    n_obs=20,           # quarterly observations
    first_call=4,       # first autocall observation (index 4 = end of year 1)
    ac_barrier=1.00,    # autocall trigger, % of initial
    cpn_barrier=0.70,   # coupon barrier, % of initial
    prot_barrier=0.60,  # capital protection barrier at maturity (European)
    reoffer=0.984,      # fair value target = 100% - 1.0% distrib - 0.6% structuring
)


def simulate_fixings(n_paths, params, rng=None, sigma=None, S0=None, r=None,
                     q=None, antithetic=True):
    """Exact GBM sampling at the n_obs quarterly dates. Returns (n_paths, n_obs)
    array of index levels. Antithetic variates for variance reduction."""
    p = params
    sigma = p["sigma"] if sigma is None else sigma
    S0 = p["S0"] if S0 is None else S0
    r = p["r"] if r is None else r
    q = p["q"] if q is None else q
    rng = np.random.default_rng(42) if rng is None else rng

    dt = p["T"] / p["n_obs"]
    n_half = n_paths // 2
    z = rng.standard_normal((n_half, p["n_obs"]))
    z = np.vstack([z, -z]) if antithetic else rng.standard_normal((n_paths, p["n_obs"]))
    drift = (r - q - 0.5 * sigma**2) * dt
    log_incr = drift + sigma * np.sqrt(dt) * z
    return S0 * np.exp(np.cumsum(log_incr, axis=1))


def price_legs(fixings, params, r=None, fund_spread=None):
    """Decompose the note PV into capital leg K and coupon-unit leg A so that
    PV(c) = K + c * A  (c expressed in % of notional per quarter, notional=100).

    Returns dict with K, A (per 100 notional, coupon unit = 1% of notional),
    plus diagnostics: autocall probabilities, expected life, loss stats."""
    p = params
    r = p["r"] if r is None else r
    s = p["fund_spread"] if fund_spread is None else fund_spread
    n_paths, n_obs = fixings.shape
    dt = p["T"] / n_obs
    t = dt * np.arange(1, n_obs + 1)
    df = np.exp(-(r + s) * t)

    lvl = fixings / p["S0"]
    alive = np.ones(n_paths, dtype=bool)
    coupons_paid = np.zeros(n_paths)          # count of coupons already paid
    K = np.zeros(n_paths)                     # PV capital leg per path
    A = np.zeros(n_paths)                     # PV coupon units (x c) per path
    call_obs = np.full(n_paths, -1)           # observation index of autocall

    for i in range(n_obs - 1):
        li = lvl[:, i]
        # coupon payment (memory): pay all owed coupons if above coupon barrier
        pay = alive & (li >= p["cpn_barrier"])
        owed = (i + 1) - coupons_paid
        A[pay] += owed[pay] * df[i]
        coupons_paid[pay] = i + 1
        # autocall
        if i + 1 >= p["first_call"]:
            called = alive & (li >= p["ac_barrier"])
            K[called] += 100.0 * df[i]
            call_obs[called] = i
            alive &= ~called

    # maturity
    lf = lvl[:, -1]
    m = alive
    pay_c = m & (lf >= p["cpn_barrier"])
    owed = n_obs - coupons_paid
    A[pay_c] += owed[pay_c] * df[-1]
    protected = m & (lf >= p["prot_barrier"])
    K[protected] += 100.0 * df[-1]
    losing = m & (lf < p["prot_barrier"])
    K[losing] += 100.0 * lf[losing] * df[-1]

    # diagnostics
    called_mask = call_obs >= 0
    life = np.where(called_mask, (call_obs + 1) * dt, p["T"])
    ac_prob = np.array([(call_obs == i).mean() for i in range(n_obs)])
    out = dict(
        K=K.mean(), A=A.mean(),
        K_se=K.std() / np.sqrt(n_paths),
        ac_prob=ac_prob,
        p_called=called_mask.mean(),
        p_loss=losing.mean(),
        avg_loss_given_loss=(1 - lf[losing]).mean() if losing.any() else 0.0,
        exp_life=life.mean(),
        p_full_capital_no_call=(protected & ~pay_c).mean(),
    )
    return out


def solve_coupon(legs, params):
    """Coupon (in % of notional per quarter) s.t. K + c*A = reoffer*100."""
    return (params["reoffer"] * 100.0 - legs["K"]) / legs["A"]


def note_pv(fixings, params, coupon, **kw):
    legs = price_legs(fixings, params, **kw)
    return legs["K"] + coupon * legs["A"]


def greeks(params, coupon, n_paths=400_000, seed=7):
    """Bump-and-revalue with common random numbers."""
    p = params
    rng = lambda: np.random.default_rng(seed)
    base = note_pv(simulate_fixings(n_paths, p, rng()), p, coupon)

    dS = 1.0
    up = note_pv(simulate_fixings(n_paths, p, rng(), S0=p["S0"] + dS), p, coupon)
    dn = note_pv(simulate_fixings(n_paths, p, rng(), S0=p["S0"] - dS), p, coupon)
    delta = (up - dn) / (2 * dS)
    gamma = (up - 2 * base + dn) / dS**2

    dv = 0.01
    vup = note_pv(simulate_fixings(n_paths, p, rng(), sigma=p["sigma"] + dv), p, coupon)
    vdn = note_pv(simulate_fixings(n_paths, p, rng(), sigma=p["sigma"] - dv), p, coupon)
    vega = (vup - vdn) / 2  # per vol point

    dr = 0.001
    rup = note_pv(simulate_fixings(n_paths, p, rng(), r=p["r"] + dr), p, coupon,
                  r=p["r"] + dr)
    rdn = note_pv(simulate_fixings(n_paths, p, rng(), r=p["r"] - dr), p, coupon,
                  r=p["r"] - dr)
    rho = (rup - rdn) / 2 / 10  # per bp, then x10bp -> report per 10bp

    fup = note_pv(simulate_fixings(n_paths, p, rng()), p, coupon,
                  fund_spread=p["fund_spread"] + dr)
    credit_dv = (fup - base) / 10  # per bp of funding spread, reported per 10bp? keep per 10bp

    return dict(pv=base, delta=delta, gamma=gamma, vega=vega,
                rho_10bp=rho * 10, credit_10bp=credit_dv * 10)


if __name__ == "__main__":
    p = PARAMS
    N = 800_000
    fix = simulate_fixings(N, p)
    legs = price_legs(fix, p)
    c = solve_coupon(legs, p)
    c_round = round(c / 0.05) * 0.05  # round to nearest 0.05%

    print(f"Capital leg K            : {legs['K']:.3f}  (se {legs['K_se']:.3f})")
    print(f"Coupon annuity A         : {legs['A']:.3f}")
    print(f"Fair coupon (exact)      : {c:.4f}% / quarter  ({4*c:.3f}% p.a.)")
    print(f"Marketed coupon (rounded): {c_round:.2f}% / quarter ({4*c_round:.2f}% p.a.)")
    pv_r = legs["K"] + c_round * legs["A"]
    print(f"PV at marketed coupon    : {pv_r:.3f}%  -> total margin {100-pv_r:.3f}%")
    print(f"P(autocalled)            : {legs['p_called']*100:.1f}%")
    print(f"Expected life            : {legs['exp_life']:.2f}y")
    print(f"P(capital loss)          : {legs['p_loss']*100:.2f}%")
    print(f"E[loss | loss]           : {legs['avg_loss_given_loss']*100:.1f}%")
    print(f"Autocall prob by obs     : {np.round(legs['ac_prob']*100,1)}")

    g = greeks(p, c_round, n_paths=400_000)
    print("\nGreeks (per 100 notional, marketed coupon):")
    for k, v in g.items():
        print(f"  {k:12s}: {v:+.4f}")
