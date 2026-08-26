"""Failure score for a scenario under a given portfolio and mandate."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from market_sim import MarketScenario, generate_prices
from rebalance_algo import Mandate, Portfolio, rebalance, result_summary


@dataclass
class FitnessResult:
    severity: float
    unresolved_count: int
    worst_violation: float
    instability_count: int
    runtime_ms: float
    summary: dict


def evaluate(scenario: MarketScenario, portfolio: Portfolio, mandate: Mandate) -> FitnessResult:
    started = perf_counter()
    prices = generate_prices(scenario)
    result = rebalance(portfolio, mandate, prices)
    summary = result_summary(result, mandate, prices)
    breaches = summary["breaches"]
    runtime_ms = (perf_counter() - started) * 1_000
    worst = max(breaches.values(), default=0.0)
    flags = len(summary["flags"])
    # Clear, tuneable components: count, depth, pathological numerical state, cost.
    severity = 15.0 * len(breaches) + 220.0 * worst + 500.0 * flags + 0.02 * runtime_ms
    return FitnessResult(severity, len(breaches), worst, flags, runtime_ms, summary)
