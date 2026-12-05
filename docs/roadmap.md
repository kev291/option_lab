# Options Lab — Step-by-Step Python Options & Volatility Project

A lightweight, pure-Python project for learning quantitative options pricing, Greeks, implied volatility surfaces, and multi-leg strategy payoffs without frontend/TypeScript boilerplate.

---

## 1. Project Goals
- Implement **Black-Scholes-Merton (BSM)** pricing and analytical **Greeks** from scratch.
- Solve for **Implied Volatility (IV)** from live market option prices using numerical root-finding.
- Pull and clean **live option chains** (`yfinance`) and visualize the **Volatility Smile** and **3D Volatility Surface**.
- Build and analyze **multi-leg option strategies** (Vertical Spreads, Straddles, Iron Condors, Collars) with Expiration vs. $T+0$ P&L curves and breakevens.

---

## 2. Project Structure

The [README](../README.md) lists the files available today. This layout also shows where later milestones will add modules.

```text
option_lab/
├── pyproject.toml        # Project metadata, uv dependencies, ruff & pytest config
├── uv.lock               # Locked dependency graph for reproducible uv sync
├── README.md             # Setup, pricing example, and exercise status
├── docs/
│   └── roadmap.md        # This project plan
├── option_lab/
│   ├── __init__.py
│   ├── pricing.py        # BSM pricing and guided exercises
│   ├── data.py           # Planned live option chain pipeline
│   └── payoffs.py        # Planned multi-leg strategy engine
├── tests/
│   └── test_pricing.py   # Put-call parity, BSM benchmarks, finite-difference Greeks, IV round-trip
└── app.py                # Planned Streamlit + Plotly dashboard
```

---

## 3. Core Mathematical Foundations

### Black-Scholes-Merton (with continuous dividend yield $q$)
$$d_1 = \frac{\ln(S/K) + (r - q + \frac{1}{2}\sigma^2)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

- **Call:** $C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2)$
- **Put:** $P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)$
- **Put-Call Parity:** $C - P = S e^{-qT} - K e^{-rT}$

### Analytical Greeks
- **Delta ($\Delta$):** Sensitivity to \$1 move in spot $S$.
- **Gamma ($\Gamma$):** Rate of change of Delta per \$1 move in $S$.
- **Theta ($\Theta$):** Time decay per calendar day ($\Theta_{\text{annual}} / 365$).
- **Vega ($\nu$):** Sensitivity to a +1 percentage point (+0.01) move in volatility $\sigma$.
- **Rho ($\rho$):** Sensitivity to a +1 percentage point (+0.01) move in interest rate $r$.

### Implied Volatility Solver
Given an observed market mid-price $V_{\text{mkt}}$, invert BSM using Brent's method (`scipy.optimize.brentq`) to find $\sigma$ such that:
$$V_{\text{BSM}}(S, K, T, r, q, \sigma) - V_{\text{mkt}} = 0$$
Contracts violating no-arbitrage bounds are filtered out (`NaN`).

---

## 4. 3-Milestone Roadmap

### Milestone 1: Core Math & Unit Tests (`option_lab/pricing.py`, `tests/test_pricing.py`)
- Implement `d1_d2`, `bsm_price`, `bsm_greeks`, `no_arbitrage_bounds`, and `implied_volatility`.
- Verify with `pytest`:
  - Put-Call Parity holds to $< 10^{-9}$.
  - Analytical Greeks match central finite-difference approximations.
  - IV solver recovers known $\sigma$ to $< 10^{-6}$ and handles arbitrage-violating quotes cleanly.

### Milestone 2: Live Option Chain Pipeline (`option_lab/data.py`)
- Fetch spot price, expiration dates, and option chains via `yfinance`.
- Estimate risk-free rate from 13-week Treasury yield (`^IRX`).
- Filter illiquid quotes (zero bid, zero volume, wide bid-ask spreads).
- Enrich every contract with mid-price, DTE, implied volatility, and Greeks.
- Compute **ATM Expected Move** from the nearest ATM straddle.

### Milestone 3: Strategy Payoffs & Dashboard (`option_lab/payoffs.py`, `app.py`)
- Multi-leg strategy engine supporting calls, puts, and stock legs with presets (`Bull Call Spread`, `Long Straddle`, `Iron Condor`, `Protective Collar`).
- Compute net debit/credit, breakevens, max profit/loss, and aggregated portfolio Greeks.
- Interactive `Streamlit` + `Plotly` UI:
  1. **Option Chain & Greeks Table**
  2. **Volatility Smile & 3D Vol Surface**
  3. **Multi-Leg Payoff Lab** (Expiration vs. $T+0$ BSM curve)

---

## 5. Setup & Run Commands

```powershell
# Create .venv and install locked dependencies
uv sync --locked

# Run Milestone 1 unit tests (all or per exercise)
uv run pytest -v
uv run pytest -v -k TestD1D2
uv run pytest -v -k "TestBSMPrice or TestPutCallParity"
uv run pytest -v -k TestBSMGreeks
uv run pytest -v -k TestImpliedVolatility

# Add Milestone 2 & 3 packages when ready
uv add yfinance plotly streamlit

# Launch dashboard (once Milestone 3 is built)
uv run streamlit run app.py
```
