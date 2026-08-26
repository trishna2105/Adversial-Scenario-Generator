"""Pluggable adversarial-search interface and a genetic implementation."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from copy import deepcopy
from typing import Callable

import numpy as np

from fitness import FitnessResult, evaluate
from market_sim import MarketScenario, Shock
from rebalance_algo import Mandate, Portfolio


class ScenarioSearcher(ABC):
    """Stable seam for a future RL or generative scenario searcher."""
    @abstractmethod
    def run(self) -> tuple[MarketScenario, FitnessResult, list[float]]: ...


@dataclass
class GeneticConfig:
    population_size: int = 36
    generations: int = 50
    elite_fraction: float = 0.20
    mutation_rate: float = 0.70
    seed: int = 7


class GeneticScenarioEvolver(ScenarioSearcher):
    def __init__(self, portfolio: Portfolio, mandate: Mandate, config: GeneticConfig = GeneticConfig()):
        self.portfolio, self.mandate, self.config = portfolio, mandate, config
        self.rng = np.random.default_rng(config.seed)
        self.history: list[tuple[MarketScenario, FitnessResult]] = []

    def _random(self) -> MarketScenario:
        n = len(self.portfolio.shares)
        corr = np.eye(n)
        for i in range(n):
            for j in range(i):
                corr[i, j] = corr[j, i] = self.rng.uniform(-0.2, 0.8)
        shocks = [Shock("drop", int(self.rng.integers(2, 18)), [int(self.rng.integers(n))], float(self.rng.uniform(0.02, 0.45)))]
        return MarketScenario(seed=int(self.rng.integers(2**32 - 1)), volatility=self.rng.uniform(0.10, 0.55, n).tolist(), correlation=corr.tolist(), shocks=shocks)

    def _mutate(self, scenario: MarketScenario) -> MarketScenario:
        child = deepcopy(scenario)
        child.seed = int(self.rng.integers(2**32 - 1))
        child.volatility = np.clip(np.asarray(child.volatility) * self.rng.lognormal(0, 0.22, len(child.volatility)), 0.04, 1.5).tolist()
        if child.shocks and self.rng.random() < 0.8:
            shock = child.shocks[int(self.rng.integers(len(child.shocks)))]
            shock.step = int(np.clip(shock.step + self.rng.integers(-3, 4), 0, child.steps - 1))
            shock.magnitude = float(np.clip(shock.magnitude + self.rng.normal(0, 0.10), 0.01, 0.90))
        if self.rng.random() < 0.35:
            child.shocks.append(Shock("vol_spike", int(self.rng.integers(child.steps)), [int(self.rng.integers(len(child.drift)))], float(self.rng.uniform(0.3, 3.0)), int(self.rng.integers(1, 6))))
        if self.rng.random() < 0.20:
            child.shocks.append(Shock("correlation_breakdown", int(self.rng.integers(child.steps)), [], float(self.rng.uniform(0.2, 0.9)), int(self.rng.integers(1, 6))))
        return child

    def _crossover(self, a: MarketScenario, b: MarketScenario) -> MarketScenario:
        child = deepcopy(a)
        child.seed = int(self.rng.integers(2**32 - 1))
        child.volatility = np.where(self.rng.random(len(a.volatility)) < .5, a.volatility, b.volatility).tolist()
        child.shocks = deepcopy(a.shocks[:1] + b.shocks[:1])
        return child

    def run(self) -> tuple[MarketScenario, FitnessResult, list[float]]:
        population = [self._random() for _ in range(self.config.population_size)]
        maxima: list[float] = []
        for _ in range(self.config.generations):
            ranked = sorted(((evaluate(s, self.portfolio, self.mandate), s) for s in population), key=lambda pair: pair[0].severity, reverse=True)
            self.history.extend((s, score) for score, s in ranked)
            # This best-so-far curve is monotone and makes convergence visible.
            maxima.append(max(ranked[0][0].severity, maxima[-1] if maxima else float("-inf")))
            elite_count = max(2, int(self.config.population_size * self.config.elite_fraction))
            elites = [s for _, s in ranked[:elite_count]]
            population = deepcopy(elites)
            while len(population) < self.config.population_size:
                a, b = self.rng.choice(elites, 2, replace=True)
                child = self._crossover(a, b)
                population.append(self._mutate(child) if self.rng.random() < self.config.mutation_rate else child)
        best_scenario, best_result = max(self.history, key=lambda pair: pair[1].severity)
        return best_scenario, best_result, maxima
