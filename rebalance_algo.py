"""A deliberately simple rebalancer and deterministic post-trade rules engine."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Portfolio:
    shares: list[float] = field(default_factory=lambda: [500.0, 280.0, 400.0, 160.0])
    cash: float = 2_500.0


@dataclass
class Mandate:
    target_weights: list[float] = field(default_factory=lambda: [0.30, 0.25, 0.25, 0.15])
    max_weights: list[float] = field(default_factory=lambda: [0.38, 0.32, 0.32, 0.22])
    min_cash_weight: float = 0.03
    max_turnover: float = 0.18
    max_sector_weight: float = 0.55  # assets 0/1 are sector A; assets 2/3 sector B


@dataclass
class RebalanceResult:
    shares: np.ndarray
    cash: float
    trades: np.ndarray
    instability_flags: list[str]


def rebalance(portfolio: Portfolio, mandate: Mandate, prices: np.ndarray) -> RebalanceResult:
    """Greedy one-pass rebalancer, intentionally prone to interacting constraints."""
    start_prices = np.asarray(prices[0], dtype=float)
    end_prices = np.asarray(prices[-1], dtype=float)
    shares = np.asarray(portfolio.shares, dtype=float).copy()
    flags: list[str] = []
    if not np.all(np.isfinite(end_prices)) or np.any(end_prices <= 0):
        return RebalanceResult(shares, portfolio.cash, np.zeros_like(shares), ["invalid_price"])
    start_value = float(shares @ start_prices + portfolio.cash)
    value = float(shares @ end_prices + portfolio.cash)
    if not np.isfinite(value) or value <= 0:
        return RebalanceResult(shares, portfolio.cash, np.zeros_like(shares), ["non_positive_nav"])

    targets = np.asarray(mandate.target_weights) * value
    max_values = np.asarray(mandate.max_weights) * value
    trades = np.zeros_like(shares)
    turnover_budget = mandate.max_turnover * start_value
    spent_turnover = 0.0
    cash = float(portfolio.cash)

    # Sell overweights first, then buy underweight positions with remaining budget.
    holdings = shares * end_prices
    for i in np.where(holdings > max_values)[0]:
        sell_value = min(holdings[i] - max_values[i], turnover_budget - spent_turnover)
        quantity = max(0.0, sell_value / end_prices[i])
        shares[i] -= quantity
        trades[i] -= quantity
        cash += sell_value
        spent_turnover += sell_value
    for i in np.argsort(targets - shares * end_prices)[::-1]:
        deficit = max(0.0, targets[i] - shares[i] * end_prices[i])
        reserve = mandate.min_cash_weight * value
        buy_value = min(deficit, max(0.0, cash - reserve), max(0.0, turnover_budget - spent_turnover))
        quantity = buy_value / end_prices[i]
        shares[i] += quantity
        trades[i] += quantity
        cash -= buy_value
        spent_turnover += buy_value
    if not np.all(np.isfinite(shares)) or not np.isfinite(cash):
        flags.append("non_finite_trade_state")
    return RebalanceResult(shares, cash, trades, flags)


def measure_breaches(result: RebalanceResult, mandate: Mandate, prices: np.ndarray) -> dict[str, float]:
    """Return normalized breach magnitudes; zero means the rule is satisfied."""
    end_prices = np.asarray(prices[-1], dtype=float)
    values = result.shares * end_prices
    nav = float(values.sum() + result.cash)
    if not np.isfinite(nav) or nav <= 0:
        return {"invalid_nav": 1.0}
    weights = values / nav
    breaches: dict[str, float] = {}
    for i, excess in enumerate(weights - np.asarray(mandate.max_weights)):
        if excess > 1e-8:
            breaches[f"max_weight_{i}"] = float(excess)
    cash_shortfall = mandate.min_cash_weight - result.cash / nav
    if cash_shortfall > 1e-8:
        breaches["min_cash"] = float(cash_shortfall)
    for name, indices in (("sector_a", [0, 1]), ("sector_b", [2, 3])):
        excess = float(weights[indices].sum() - mandate.max_sector_weight)
        if excess > 1e-8:
            breaches[f"{name}_max"] = excess
    return breaches


def result_summary(result: RebalanceResult, mandate: Mandate, prices: np.ndarray) -> dict[str, Any]:
    breaches = measure_breaches(result, mandate, prices)
    return {"breaches": breaches, "flags": result.instability_flags, "trades": result.trades.tolist()}
