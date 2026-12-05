# Option Lab

Option Lab is a Python learning project for pricing European call and put options with the Black–Scholes–Merton model. The current exercises cover the model’s `d1` and `d2` terms, option prices with continuous dividends, and put–call parity.

## Setup

Use Python 3.12 or later and [install uv](https://docs.astral.sh/uv/getting-started/installation/). Clone the repository and sync its locked dependencies from your terminal.

```sh
git clone https://github.com/kev291/option_lab.git
cd option_lab
uv sync --locked
```

## Price an option

From the repository root, start Python with `uv run --locked python` and paste the example below.

```python
from option_lab.pricing import bsm_price

inputs = dict(S=42.0, K=40.0, T=0.5, r=0.10, sigma=0.20)

print(round(bsm_price(**inputs, option_type="call"), 2))  # 4.76
print(round(bsm_price(**inputs, option_type="put"), 2))   # 0.81
```

`S` is the spot price, `K` is the strike, and `T` is time to expiry in years. Use annual decimals for the continuously compounded risk-free rate `r`, volatility `sigma`, and continuous dividend yield `q`. The example uses the default `q=0.0`.

## Run the exercises

```sh
# Check the implemented pricing exercises
uv run --locked pytest -q -k "TestD1D2 or TestBSMPrice or TestPutCallParity"

# Run the full Milestone 1 suite
uv run --locked pytest -q
```

The full suite includes the unfinished exercises for analytical Greeks, no-arbitrage bounds, and implied volatility. Those exercises currently raise `NotImplementedError`.

## Repository layout

- [`option_lab/pricing.py`](option_lab/pricing.py) contains the pricing code and guided exercises.
- [`tests/test_pricing.py`](tests/test_pricing.py) covers benchmark prices, boundaries, put–call parity, and the remaining exercises.
- [`docs/roadmap.md`](docs/roadmap.md) covers the model equations and plans for live option chains, strategy payoffs, and a dashboard.
- [`src/pricing.py`](src/pricing.py) supports existing `src.pricing` imports.
- [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock) define and lock the project dependencies.
