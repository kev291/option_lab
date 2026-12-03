"""Black-Scholes-Merton pricing, analytical Greeks, and implied volatility solver.

Milestone 1 Guided Exercises:
    Implement the functions below in order (1.1 -> 1.2 -> 1.3 -> 1.4) and verify
    each step with ``uv run pytest -v``.
"""

import math  # noqa: F401  # Available for your implementation
from typing import Literal, TypedDict

from scipy.optimize import brentq  # noqa: F401  # Available for your implementation
from scipy.stats import norm  # noqa: F401  # Available for your implementation

OptionType = Literal["call", "put"]


class GreeksDict(TypedDict):
    """Container for first- and second-order analytical BSM Greeks."""

    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float


def d1_d2(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
) -> tuple[float, float]:
    """Compute the Black-Scholes-Merton ``d1`` and ``d2`` terms (Exercise 1.1).

    Args:
        S: Current spot price of the underlying asset (must be > 0).
        K: Option strike price (must be > 0).
        T: Time to expiration in years, e.g., 30 / 365 (must be > 0).
        r: Continuously compounded risk-free annual interest rate (e.g., 0.05 for 5%).
        sigma: Annualized volatility (must be > 0, e.g., 0.20 for 20%).
        q: Continuously compounded annual dividend yield (default 0.0).

    Returns:
        Tuple ``(d1, d2)`` as Python floats.

    Raises:
        ValueError: If ``S <= 0``, ``K <= 0``, ``T <= 0``, or ``sigma <= 0``.

    Hints:
        - ``d1 = (ln(S / K) + (r - q + 0.5 * sigma^2) * T) / (sigma * sqrt(T))``
        - ``d2 = d1 - sigma * sqrt(T)``
    """
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        raise ValueError("All inputs must be positive.")
    
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return float(d1), float(d2)
   


def bsm_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: OptionType = "call",
    q: float = 0.0,
) -> float:
    """Compute the European option price under Black-Scholes-Merton (Exercise 1.2).

    Args:
        S: Current spot price (must be > 0).
        K: Option strike price (must be > 0).
        T: Time to expiration in years (must be >= 0).
        r: Continuously compounded risk-free annual interest rate.
        sigma: Annualized volatility (must be >= 0).
        option_type: ``"call"`` or ``"put"``.
        q: Continuously compounded annual dividend yield (default 0.0).

    Returns:
        Theoretical European option price as a float.

    Raises:
        ValueError: If ``S <= 0``, ``K <= 0``, ``T < 0``, ``sigma < 0``,
            or ``option_type`` is not ``"call"`` or ``"put"``.

    Boundary Rules:
        1. At expiration (``T == 0``): return immediate intrinsic payoff
           (``max(S - K, 0.0)`` for calls, ``max(K - S, 0.0)`` for puts).
        2. Zero volatility (``sigma == 0`` with ``T > 0``): return deterministic
           discounted forward intrinsic value:
           - Call: ``max(S * exp(-q * T) - K * exp(-r * T), 0.0)``
           - Put:  ``max(K * exp(-r * T) - S * exp(-q * T), 0.0)``
        3. Interior (``T > 0`` and ``sigma > 0``): use ``d1_d2`` and
           ``scipy.stats.norm.cdf`` for ``N(x)``. Note ``N(-x) = 1 - N(x)``.
    """
    
    if S <= 0 or K <= 0 or T < 0 or sigma < 0 or option_type not in {"call", "put"}:
        raise ValueError("Invalid input parameters")
    
    if T == 0:
        return max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
    elif sigma == 0 and T > 0:
        return max(S * math.exp(-q * T) - K * math.exp(-r * T), 0.0) if option_type == "call" else max(K * math.exp(-r * T) - S * math.exp(-q * T), 0.0)
    elif T > 0 and sigma > 0:
        d1, d2 = d1_d2(S=S, K=K, T=T, r=r, sigma=sigma, q=q)
        if option_type == "call":
            return float(
                S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
            )
        return float(
            K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)
            )

def bsm_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: OptionType = "call",
    q: float = 0.0,
) -> GreeksDict:
    """Compute analytical Black-Scholes-Merton Greeks (Exercise 1.3).

    Args:
        S: Current spot price (must be > 0).
        K: Option strike price (must be > 0).
        T: Time to expiration in years (must be > 0).
        r: Continuously compounded risk-free annual interest rate.
        sigma: Annualized volatility (must be > 0).
        option_type: ``"call"`` or ``"put"``.
        q: Continuously compounded annual dividend yield (default 0.0).

    Returns:
        ``GreeksDict`` with exact scaling conventions:
            - ``delta``: Sensitivity to a +$1 move in spot ``S`` (``dV/dS``).
              Includes the ``exp(-q * T)`` factor when ``q != 0``.
            - ``gamma``: Rate of change of delta per +$1 move in ``S``
              (``d^2V/dS^2``). Identical for calls and puts; includes ``exp(-q * T)``.
            - ``theta``: Time decay **per calendar day**, i.e. ``(-dV/dT) / 365.0``.
              Include the dividend yield term (``+q * S * exp(-q * T) * N(d1)`` for
              calls, ``-q * S * exp(-q * T) * N(-d1)`` for puts) before dividing
              by ``365.0``.
            - ``vega``: Sensitivity to a +1 percentage point (+0.01) move in
              volatility ``sigma``, i.e. ``(dV/dsigma) / 100.0``. Identical for
              calls and puts; includes ``exp(-q * T)``.
            - ``rho``: Sensitivity to a +1 percentage point (+0.01) move in
              interest rate ``r``, i.e. ``(dV/dr) / 100.0``.

    Raises:
        ValueError: If ``S <= 0``, ``K <= 0``, ``T <= 0``, ``sigma <= 0``,
            or ``option_type`` is not ``"call"`` or ``"put"``.

    Hints:
        - Use ``norm.cdf(x)`` for ``N(x)`` and ``norm.pdf(x)`` for the standard
          normal density ``n(x) = exp(-0.5 * x^2) / sqrt(2 * pi)``.
    """
    raise NotImplementedError("TODO (Exercise 1.3): implement bsm_greeks")


def no_arbitrage_bounds(
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: OptionType = "call",
    q: float = 0.0,
) -> tuple[float, float]:
    """Compute European no-arbitrage price bounds ``(lower, upper)`` (Exercise 1.4a).

    Args:
        S: Current spot price (must be > 0).
        K: Option strike price (must be > 0).
        T: Time to expiration in years (must be >= 0).
        r: Continuously compounded risk-free annual interest rate.
        option_type: ``"call"`` or ``"put"``.
        q: Continuously compounded annual dividend yield (default 0.0).

    Returns:
        Tuple ``(lower_bound, upper_bound)``:
            - Call: ``(max(S * exp(-q * T) - K * exp(-r * T), 0.0), S * exp(-q * T))``
            - Put:  ``(max(K * exp(-r * T) - S * exp(-q * T), 0.0), K * exp(-r * T))``

    Raises:
        ValueError: If ``S <= 0``, ``K <= 0``, ``T < 0``, or ``option_type``
            is not ``"call"`` or ``"put"``.
    """
    raise NotImplementedError("TODO (Exercise 1.4a): implement no_arbitrage_bounds")


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: OptionType = "call",
    q: float = 0.0,
    vol_low: float = 1e-6,
    vol_high: float = 5.0,
    xtol: float = 1e-8,
) -> float:
    """Invert BSM via Brent's method to solve for implied volatility (Exercise 1.4b).

    Args:
        market_price: Observed option price (e.g., bid-ask mid-price).
        S: Current spot price (must be > 0).
        K: Option strike price (must be > 0).
        T: Time to expiration in years.
        r: Continuously compounded risk-free annual interest rate.
        option_type: ``"call"`` or ``"put"``.
        q: Continuously compounded annual dividend yield (default 0.0).
        vol_low: Lower bracket bound for ``brentq`` (default ``1e-6``).
        vol_high: Upper bracket bound for ``brentq`` (default ``5.0``).
        xtol: Convergence tolerance passed to ``brentq`` (default ``1e-8``).

    Returns:
        Implied volatility ``sigma`` as a float, or ``float("nan")`` if the quote
        is non-positive, NaN, expired (``T <= 0``), violates strict European
        no-arbitrage bounds, or cannot be bracketed/converged on ``[vol_low, vol_high]``.

    Raises:
        ValueError: If contract specs are invalid (``S <= 0``, ``K <= 0``,
            or ``option_type`` is not ``"call"`` or ``"put"``).

    Hints:
        1. Validate contract specs (``S``, ``K``, ``option_type``) first.
        2. Return ``float("nan")`` (do not raise) when ``math.isnan(market_price)``,
           ``market_price <= 0``, or ``T <= 0``.
        3. Use ``no_arbitrage_bounds`` and return ``float("nan")`` unless
           ``lower < market_price < upper`` (strict inequality is needed for a
           finite positive volatility ``sigma > 0``).
        4. Define ``f(sigma) = bsm_price(S, K, T, r, sigma, option_type, q) - market_price``
           and call ``brentq(f, vol_low, vol_high, xtol=xtol)``, catching ``ValueError``
           (e.g., if ``f(vol_low)`` and ``f(vol_high)`` do not have opposite signs)
           to return ``float("nan")``.
    """
    raise NotImplementedError("TODO (Exercise 1.4b): implement implied_volatility")
