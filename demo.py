"""Run `python demo.py` to evolve and export adversarial rebalance scenarios."""
from __future__ import annotations

from pathlib import Path

from evolver import GeneticConfig, GeneticScenarioEvolver
from gallery import export_failure_case
from rebalance_algo import Mandate, Portfolio


def write_severity_plot_svg(values: list[float], path: Path) -> None:
    """Create a dependency-free chart so the demo only needs NumPy."""
    width, height, margin = 800, 400, 52
    lo, hi = min(values), max(values)
    span = max(hi - lo, 1.0)
    points = []
    for i, value in enumerate(values):
        x = margin + i * (width - 2 * margin) / max(1, len(values) - 1)
        y = height - margin - (value - lo) * (height - 2 * margin) / span
        points.append(f"{x:.1f},{y:.1f}")
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/><text x="{margin}" y="28" font-family="sans-serif" font-size="18">Maximum failure severity by generation</text>
<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#555"/><line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#555"/>
<polyline fill="none" stroke="#b42318" stroke-width="3" points="{' '.join(points)}"/>
<text x="{width/2-42}" y="{height-12}" font-family="sans-serif" font-size="13">Generation</text><text x="{margin+6}" y="{height-margin-8}" font-family="sans-serif" font-size="12">{hi:.1f}</text>
</svg>'''
    path.write_text(svg)


def main() -> None:
    evolver = GeneticScenarioEvolver(Portfolio(), Mandate(), GeneticConfig(generations=50))
    worst, fitness, maxima = evolver.run()
    output = Path("output")
    case_path = export_failure_case(output / "worst_failure.json", worst, fitness)

    write_severity_plot_svg(maxima, output / "severity_by_generation.svg")

    print(f"Worst severity: {fitness.severity:.2f}")
    print(f"Breaches: {fitness.summary['breaches']}")
    print(f"Instability flags: {fitness.summary['flags']}")
    print(f"Scenario seed: {worst.seed}; shocks: {[s.__dict__ for s in worst.shocks]}")
    print(f"Reproducible test case: {case_path}")


if __name__ == "__main__":
    main()
