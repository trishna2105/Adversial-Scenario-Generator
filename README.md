# Adversarial Market-Scenario Generator

A Python tool that automatically finds market conditions where a portfolio rebalancing algorithm behaves badly. Instead of relying only on hand-written edge cases, it simulates many synthetic, correlated market paths and evolves the ones that leave the largest unresolved mandate breaches.

The project uses synthetic data only. It is intended for testing and research—not investment advice or production risk approval.

## What the project does

The generator tests a deliberately simple, greedy rebalancing algorithm against a portfolio mandate. It creates price paths with geometric Brownian motion (GBM), then injects adverse events such as sharp asset drops, volatility spikes, and correlation breakdowns.

For each scenario it:

1. Generates a deterministic correlated price path.
2. Runs the rebalancing algorithm.
3. Measures residual constraint breaches, the largest breach, numerical-instability flags, and runtime.
4. Converts those measures into a single **failure severity** score.
5. Uses a genetic algorithm to mutate and recombine the worst scenarios over successive generations.

The output is a concrete JSON test case containing the seed, model parameters, correlation matrix, and shocks required to replay the failure exactly.

## Property-based testing

Property-based testing checks broad invariants across many generated inputs rather than asserting behaviour for just a few fixed examples. This project applies that idea to market scenarios: the genetic search creates a diverse population of synthetic inputs, including difficult combinations that would be easy to miss manually.

Typical properties for a rebalancer include:

- Final asset weights must not exceed their mandate maximums.
- The portfolio must retain its minimum cash allocation.
- Sector concentration must stay within its limit.
- Trade quantities, cash, and net asset value must be finite.

The deterministic rules engine in `rebalance_algo.py` evaluates these properties after every run. A broken property becomes a breach, and its count and magnitude contribute to the failure-severity score in `fitness.py`. Once found, the scenario is saved as a conventional regression test input in `output/worst_failure.json`.

## Metamorphic testing

Metamorphic testing is useful when there is no single known “correct” trade list for every stochastic price path. Instead of checking an exact answer, it checks whether related inputs lead to results with an expected relationship.

For this project, useful metamorphic relations include:

| Input transformation | Expected relation |
| --- | --- |
| Multiply every initial and final price by the same positive constant | Final portfolio weights and normalized breach magnitudes should be unchanged. |
| Add cash while keeping holdings and prices fixed | The minimum-cash breach should not get worse. |
| Relax a maximum-weight or sector limit | The corresponding normalized breach should not increase. |
| Replay an exported scenario with the same seed and parameters | Generated prices and breach summary should be identical. |

The last relation is demonstrated by the exported JSON case: `MarketScenario.from_dict(...)` recreates the scenario and `evaluate(...)` reruns it. These relations are a natural next layer of automated tests around the rebalancer and simulator.

## Project structure

```text
.
├── market_sim.py       # Scenario model and correlated GBM price simulation
├── rebalance_algo.py   # Portfolio, mandate, simple rebalancer, breach rules
├── fitness.py          # Failure-severity calculation
├── evolver.py          # Search abstraction and genetic-algorithm implementation
├── gallery.py          # Failure ranking and reproducible JSON export
├── demo.py             # 50-generation runnable demonstration and SVG chart
├── requirements.txt    # Runtime dependency list
└── output/             # Created by the demo; JSON case and severity chart
```

`ScenarioSearcher` in `evolver.py` is the extension point. An RL or generative-model searcher can implement that interface without changing simulation, scoring, or export code.

## Install and run

Requirements: Python 3.10+ and `pip`.

```bash
python -m pip install -r requirements.txt
python demo.py
```

The demo evaluates a population of 36 scenarios for 50 generations. It prints the strongest failure found and writes:

- `output/worst_failure.json` — a replayable scenario plus its observed fitness result.
- `output/severity_by_generation.svg` — the best-so-far failure severity for every generation.

To replay an exported scenario programmatically:

```python
import json

from fitness import evaluate
from market_sim import MarketScenario
from rebalance_algo import Mandate, Portfolio

case = json.load(open("output/worst_failure.json"))
scenario = MarketScenario.from_dict(case["scenario"])
result = evaluate(scenario, Portfolio(), Mandate())
print(result.summary["breaches"])
```

## Example output

An example 50-generation run produced the following result (the exact score may vary if you change configuration or source code):

```text
Worst severity: 61.95
Breaches: {'min_cash': 0.0014482277415278667, 'sector_a_max': 0.14513857544644504}
Instability flags: []
Scenario seed: 413680970; shocks: [{'kind': 'drop', 'step': 9, 'assets': [2], 'magnitude': 0.3283064275044542, 'duration': 1}, {'kind': 'drop', 'step': 19, 'assets': [3], 'magnitude': 0.325291186127456, 'duration': 1}, {'kind': 'vol_spike', 'step': 11, 'assets': [0], 'magnitude': 1.7226210550685448, 'duration': 1}, {'kind': 'correlation_breakdown', 'step': 3, 'assets': [], 'magnitude': 0.37659890218500497, 'duration': 3}]
Reproducible test case: output/worst_failure.json
```

This means the discovered scenario left a small cash shortfall and a material sector-A concentration breach after the algorithm attempted to rebalance.

## Technologies

- **Python** — implementation language.
- **NumPy** — correlated random draws, vector arithmetic, and numerical validation.
- **Geometric Brownian motion** — synthetic stochastic price-path model.
- **Genetic algorithm** — adversarial scenario search through selection, crossover, and mutation.
- **SVG** — dependency-free chart of maximum failure severity by generation.
- **JSON** — portable, human-readable storage of reproducible failure cases.
