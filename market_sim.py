"""Deterministic synthetic market-scenario generation.

Scenarios contain their own seed and parameters, so a serialized scenario is
enough to regenerate the exact price path used by a failing test.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class Shock:
    """A disturbance applied immediately before the specified path step."""

    kind: str  # "drop", "vol_spike", or "correlation_breakdown"
    step: int
    assets: list[int] = field(default_factory=list)
    magnitude: float = 0.0
    duration: int = 1


@dataclass
class MarketScenario:
    seed: int
    steps: int = 20
    dt: float = 1.0 / 252.0
    drift: list[float] = field(default_factory=lambda: [0.06, 0.05, 0.04, 0.03])
    volatility: list[float] = field(default_factory=lambda: [0.18, 0.22, 0.16, 0.28])
    correlation: list[list[float]] = field(
        default_factory=lambda: [[1.0, 0.35, 0.20, 0.15], [0.35, 1.0, 0.30, 0.25],
                                 [0.20, 0.30, 1.0, 0.20], [0.15, 0.25, 0.20, 1.0]]
    )
    shocks: list[Shock] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MarketScenario":
        data = dict(data)
        data["shocks"] = [Shock(**shock) for shock in data.get("shocks", [])]
        return cls(**data)


def _nearest_psd_correlation(matrix: np.ndarray) -> np.ndarray:
    """Return a valid correlation matrix, robust to mutated GA candidates."""
    symmetric = (matrix + matrix.T) / 2.0
    values, vectors = np.linalg.eigh(symmetric)
    values = np.maximum(values, 1e-7)
    covariance = (vectors * values) @ vectors.T
    scale = np.sqrt(np.diag(covariance))
    corr = covariance / np.outer(scale, scale)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -0.999, 1.0)


def generate_prices(scenario: MarketScenario, initial_prices: np.ndarray | None = None) -> np.ndarray:
    """Generate `(steps + 1, assets)` positive price paths with GBM and shocks."""
    rng = np.random.default_rng(scenario.seed)
    drift = np.asarray(scenario.drift, dtype=float)
    base_vol = np.maximum(np.asarray(scenario.volatility, dtype=float), 1e-6)
    n_assets = len(drift)
    prices = np.empty((scenario.steps + 1, n_assets), dtype=float)
    prices[0] = 100.0 if initial_prices is None else np.asarray(initial_prices, dtype=float)
    corr = _nearest_psd_correlation(np.asarray(scenario.correlation, dtype=float))

    shocks_by_step: dict[int, list[Shock]] = {}
    for shock in scenario.shocks:
        shocks_by_step.setdefault(int(np.clip(shock.step, 0, scenario.steps - 1)), []).append(shock)

    for step in range(scenario.steps):
        active_vol = base_vol.copy()
        active_corr = corr.copy()
        log_jump = np.zeros(n_assets)
        for shock in scenario.shocks:
            if shock.kind == "vol_spike" and shock.step <= step < shock.step + shock.duration:
                active_vol[shock.assets] *= 1.0 + max(0.0, shock.magnitude)
            if shock.kind == "correlation_breakdown" and shock.step <= step < shock.step + shock.duration:
                # Move off-diagonal correlations toward negative correlation.
                active_corr = active_corr * (1.0 - shock.magnitude) - shock.magnitude * 0.35
                np.fill_diagonal(active_corr, 1.0)
        for shock in shocks_by_step.get(step, []):
            if shock.kind == "drop":
                log_jump[shock.assets] += np.log(max(1e-8, 1.0 - shock.magnitude))

        covariance = np.outer(active_vol, active_vol) * _nearest_psd_correlation(active_corr) * scenario.dt
        innovation = rng.multivariate_normal(np.zeros(n_assets), covariance)
        returns = (drift - 0.5 * active_vol**2) * scenario.dt + innovation + log_jump
        prices[step + 1] = np.maximum(prices[step] * np.exp(returns), 1e-8)
    return prices
