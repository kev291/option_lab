"""Unit tests for Milestone 1: Black-Scholes-Merton pricing, Greeks, and IV solver."""

import math

import pytest

from option_lab.pricing import (
    bsm_greeks,
    bsm_price,
    d1_d2,
    implied_volatility,
    no_arbitrage_bounds,
)


class TestD1D2:
    """Tests for Exercise 1.1: d1 and d2 calculation."""

    def test_hull_benchmark(self) -> None:
        # Hull, Options, Futures, and Other Derivatives (S=42, K=40, T=0.5, r=10%, sigma=20%)
        d1, d2 = d1_d2(S=42.0, K=40.0, T=0.5, r=0.10, sigma=0.20, q=0.0)
        assert d1 == pytest.approx(0.7692626281060315, abs=1e-9)
        assert d2 == pytest.approx(0.627841271868722, abs=1e-9)

    @pytest.mark.parametrize(
        ("S", "K", "T", "r", "sigma", "q"),
        [
            (100.0, 100.0, 1.0, 0.05, 0.25, 0.0),
            (100.0, 110.0, 0.25, 0.04, 0.35, 0.03),
            (250.0, 220.0, 2.0, 0.03, 0.18, 0.03),
        ],
    )
    def test_d1_minus_d2_identity(
        self, S: float, K: float, T: float, r: float, sigma: float, q: float
    ) -> None:
        d1, d2 = d1_d2(S=S, K=K, T=T, r=r, sigma=sigma, q=q)
        assert (d1 - d2) == pytest.approx(sigma * math.sqrt(T), abs=1e-12)

    @pytest.mark.parametrize(
        ("S", "K", "T", "sigma"),
        [
            (0.0, 100.0, 0.5, 0.2),
            (-10.0, 100.0, 0.5, 0.2),
            (100.0, 0.0, 0.5, 0.2),
            (100.0, -5.0, 0.5, 0.2),
            (100.0, 100.0, 0.0, 0.2),
            (100.0, 100.0, -0.5, 0.2),
            (100.0, 100.0, 0.5, 0.0),
            (100.0, 100.0, 0.5, -0.1),
        ],
    )
    def test_invalid_inputs_raise(
        self, S: float, K: float, T: float, sigma: float
    ) -> None:
        with pytest.raises(ValueError):
            d1_d2(S=S, K=K, T=T, r=0.05, sigma=sigma)
    


class TestBSMPrice:
    """Tests for Exercise 1.2: BSM option pricing and boundary cases."""

    def test_hull_benchmark(self) -> None:
        call_px = bsm_price(S=42.0, K=40.0, T=0.5, r=0.10, sigma=0.20, option_type="call")
        put_px = bsm_price(S=42.0, K=40.0, T=0.5, r=0.10, sigma=0.20, option_type="put")
        assert call_px == pytest.approx(4.759422392871528, abs=1e-8)
        assert put_px == pytest.approx(0.8085993729000958, abs=1e-8)

    def test_continuous_dividend_benchmark(self) -> None:
        call_px = bsm_price(
            S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25, option_type="call", q=0.02
        )
        put_px = bsm_price(
            S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25, option_type="put", q=0.02
        )
        assert call_px == pytest.approx(11.123761928058123, abs=1e-8)
        assert put_px == pytest.approx(8.226837047454005, abs=1e-8)

    @pytest.mark.parametrize(
        ("S", "K", "option_type", "expected"),
        [
            (110.0, 100.0, "call", 10.0),
            (100.0, 100.0, "call", 0.0),
            (90.0, 100.0, "call", 0.0),
            (110.0, 100.0, "put", 0.0),
            (100.0, 100.0, "put", 0.0),
            (90.0, 100.0, "put", 10.0),
        ],
    )
    def test_expiration_intrinsic_payoff(
        self, S: float, K: float, option_type: str, expected: float
    ) -> None:
        px = bsm_price(S=S, K=K, T=0.0, r=0.05, sigma=0.25, option_type=option_type)  # type: ignore[arg-type]
        assert px == pytest.approx(expected, abs=1e-12)

    def test_zero_volatility_discounted_forward_intrinsic(self) -> None:
        S, K, T, r, q = 105.0, 100.0, 0.5, 0.06, 0.02
        fwd_s = S * math.exp(-q * T)
        disc_k = K * math.exp(-r * T)
        call_px = bsm_price(S=S, K=K, T=T, r=r, sigma=0.0, option_type="call", q=q)
        put_px = bsm_price(S=S, K=K, T=T, r=r, sigma=0.0, option_type="put", q=q)
        assert call_px == pytest.approx(max(fwd_s - disc_k, 0.0), abs=1e-12)
        assert put_px == pytest.approx(max(disc_k - fwd_s, 0.0), abs=1e-12)

    @pytest.mark.parametrize(
        ("kwargs"),
        [
            {"S": 0.0, "K": 100.0, "T": 0.5, "r": 0.05, "sigma": 0.2},
            {"S": 100.0, "K": -1.0, "T": 0.5, "r": 0.05, "sigma": 0.2},
            {"S": 100.0, "K": 100.0, "T": -0.1, "r": 0.05, "sigma": 0.2},
            {"S": 100.0, "K": 100.0, "T": 0.5, "r": 0.05, "sigma": -0.1},
            {"S": 100.0, "K": 100.0, "T": 0.5, "r": 0.05, "sigma": 0.2, "option_type": "invalid"},
        ],
    )
    def test_invalid_inputs_raise(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            bsm_price(**kwargs)


class TestPutCallParity:
    """Tests for Exercise 1.2: European Put-Call Parity."""

    @pytest.mark.parametrize("K", [80.0, 100.0, 120.0])
    @pytest.mark.parametrize("T", [0.05, 1.5])
    @pytest.mark.parametrize("q", [0.0, 0.025])
    @pytest.mark.parametrize("sigma", [0.10, 0.40])
    def test_put_call_parity(self, K: float, T: float, q: float, sigma: float) -> None:
        S, r = 100.0, 0.04
        call_px = bsm_price(S=S, K=K, T=T, r=r, sigma=sigma, option_type="call", q=q)
        put_px = bsm_price(S=S, K=K, T=T, r=r, sigma=sigma, option_type="put", q=q)
        lhs = call_px - put_px
        rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
        assert lhs == pytest.approx(rhs, abs=1e-9)


class TestBSMGreeks:
    """Tests for Exercise 1.3: Analytical Greeks vs. central finite differences."""

    def test_greeks_keys(self) -> None:
        greeks = bsm_greeks(S=100.0, K=100.0, T=0.5, r=0.05, sigma=0.25, option_type="call")
        assert set(greeks.keys()) == {"delta", "gamma", "theta", "vega", "rho"}

    @pytest.mark.parametrize("option_type", ["call", "put"])
    @pytest.mark.parametrize(
        ("S", "K", "q"),
        [
            (100.0, 100.0, 0.0),
            (110.0, 95.0, 0.03),
            (90.0, 105.0, 0.03),
        ],
    )
    def test_greeks_match_finite_differences(
        self, option_type: str, S: float, K: float, q: float
    ) -> None:
        T, r, sigma = 0.5, 0.05, 0.25
        greeks = bsm_greeks(
            S=S, K=K, T=T, r=r, sigma=sigma, option_type=option_type, q=q  # type: ignore[arg-type]
        )

        h_s = 1e-4
        fd_delta = (
            bsm_price(S + h_s, K, T, r, sigma, option_type, q)  # type: ignore[arg-type]
            - bsm_price(S - h_s, K, T, r, sigma, option_type, q)  # type: ignore[arg-type]
        ) / (2 * h_s)

        h_g = 1e-3
        fd_gamma = (
            bsm_price(S + h_g, K, T, r, sigma, option_type, q)  # type: ignore[arg-type]
            - 2.0 * bsm_price(S, K, T, r, sigma, option_type, q)  # type: ignore[arg-type]
            + bsm_price(S - h_g, K, T, r, sigma, option_type, q)  # type: ignore[arg-type]
        ) / (h_g**2)

        h_t = 1e-5
        fd_theta = (
            (
                bsm_price(S, K, T - h_t, r, sigma, option_type, q)  # type: ignore[arg-type]
                - bsm_price(S, K, T + h_t, r, sigma, option_type, q)  # type: ignore[arg-type]
            )
            / (2 * h_t)
        ) / 365.0

        h_v = 1e-5
        fd_vega = (
            (
                bsm_price(S, K, T, r, sigma + h_v, option_type, q)  # type: ignore[arg-type]
                - bsm_price(S, K, T, r, sigma - h_v, option_type, q)  # type: ignore[arg-type]
            )
            / (2 * h_v)
        ) * 0.01

        h_r = 1e-5
        fd_rho = (
            (
                bsm_price(S, K, T, r + h_r, sigma, option_type, q)  # type: ignore[arg-type]
                - bsm_price(S, K, T, r - h_r, sigma, option_type, q)  # type: ignore[arg-type]
            )
            / (2 * h_r)
        ) * 0.01

        assert greeks["delta"] == pytest.approx(fd_delta, abs=1e-6)
        assert greeks["gamma"] == pytest.approx(fd_gamma, abs=1e-6)
        assert greeks["theta"] == pytest.approx(fd_theta, abs=1e-6)
        assert greeks["vega"] == pytest.approx(fd_vega, abs=1e-6)
        assert greeks["rho"] == pytest.approx(fd_rho, abs=1e-6)

    def test_structural_greek_identities(self) -> None:
        S, K, T, r, sigma, q = 102.0, 100.0, 0.75, 0.04, 0.22, 0.03
        call_g = bsm_greeks(S, K, T, r, sigma, option_type="call", q=q)
        put_g = bsm_greeks(S, K, T, r, sigma, option_type="put", q=q)

        assert (call_g["delta"] - put_g["delta"]) == pytest.approx(math.exp(-q * T), abs=1e-9)
        assert call_g["gamma"] == pytest.approx(put_g["gamma"], abs=1e-9)
        assert call_g["vega"] == pytest.approx(put_g["vega"], abs=1e-9)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"S": 0.0, "K": 100.0, "T": 0.5, "r": 0.05, "sigma": 0.2},
            {"S": 100.0, "K": 0.0, "T": 0.5, "r": 0.05, "sigma": 0.2},
            {"S": 100.0, "K": 100.0, "T": 0.0, "r": 0.05, "sigma": 0.2},
            {"S": 100.0, "K": 100.0, "T": 0.5, "r": 0.05, "sigma": 0.0},
            {"S": 100.0, "K": 100.0, "T": 0.5, "r": 0.05, "sigma": 0.2, "option_type": "invalid"},
        ],
    )
    def test_invalid_inputs_raise(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            bsm_greeks(**kwargs)


class TestImpliedVolatility:
    """Tests for Exercise 1.4: No-arbitrage bounds and Brent IV solver."""

    def test_no_arbitrage_bounds(self) -> None:
        S, K, T, r, q = 105.0, 100.0, 0.5, 0.05, 0.02
        call_lo, call_hi = no_arbitrage_bounds(S, K, T, r, option_type="call", q=q)
        put_lo, put_hi = no_arbitrage_bounds(S, K, T, r, option_type="put", q=q)

        fwd_s = S * math.exp(-q * T)
        disc_k = K * math.exp(-r * T)
        assert call_lo == pytest.approx(max(fwd_s - disc_k, 0.0), abs=1e-12)
        assert call_hi == pytest.approx(fwd_s, abs=1e-12)
        assert put_lo == pytest.approx(max(disc_k - fwd_s, 0.0), abs=1e-12)
        assert put_hi == pytest.approx(disc_k, abs=1e-12)

    @pytest.mark.parametrize("option_type", ["call", "put"])
    @pytest.mark.parametrize("K", [85.0, 100.0, 115.0])
    @pytest.mark.parametrize("sigma_true", [0.08, 0.20, 0.45, 1.20])
    @pytest.mark.parametrize("q", [0.0, 0.025])
    def test_iv_round_trip(
        self, option_type: str, K: float, sigma_true: float, q: float
    ) -> None:
        S, T, r = 100.0, 0.5, 0.04
        mkt_price = bsm_price(
            S=S, K=K, T=T, r=r, sigma=sigma_true, option_type=option_type, q=q  # type: ignore[arg-type]
        )
        iv = implied_volatility(
            market_price=mkt_price,
            S=S,
            K=K,
            T=T,
            r=r,
            option_type=option_type,  # type: ignore[arg-type]
            q=q,
        )
        assert iv == pytest.approx(sigma_true, abs=1e-6)

    def test_arbitrage_and_degenerate_quotes_return_nan(self) -> None:
        S, K, T, r, q = 110.0, 100.0, 0.5, 0.05, 0.02
        call_lo, call_hi = no_arbitrage_bounds(S, K, T, r, option_type="call", q=q)

        bad_quotes = [
            (call_lo - 0.5, T),
            (call_lo, T),
            (call_hi, T),
            (call_hi + 1.0, T),
            (0.0, T),
            (-2.0, T),
            (float("nan"), T),
            (12.0, 0.0),
            (12.0, -0.1),
        ]
        for price, expiry in bad_quotes:
            iv = implied_volatility(
                market_price=price, S=S, K=K, T=expiry, r=r, option_type="call", q=q
            )
            assert math.isnan(iv), f"Expected NaN for price={price}, T={expiry}, got {iv}"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"market_price": 5.0, "S": 0.0, "K": 100.0, "T": 0.5, "r": 0.05},
            {"market_price": 5.0, "S": 100.0, "K": -10.0, "T": 0.5, "r": 0.05},
            {
                "market_price": 5.0,
                "S": 100.0,
                "K": 100.0,
                "T": 0.5,
                "r": 0.05,
                "option_type": "invalid",
            },
        ],
    )
    def test_invalid_contract_specs_raise(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            implied_volatility(**kwargs)
