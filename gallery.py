"""Rank and export deterministic failure cases."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from evolver import GeneticScenarioEvolver


def top_failures(evolver: GeneticScenarioEvolver, limit: int = 10):
    ranked = sorted(evolver.history, key=lambda item: item[1].severity, reverse=True)
    return ranked[:limit]


def export_failure_case(path: str | Path, scenario, fitness_result) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"scenario": scenario.to_dict(), "fitness": asdict(fitness_result), "reproduction": "MarketScenario.from_dict(payload['scenario']); evaluate(scenario, Portfolio(), Mandate())"}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return path
