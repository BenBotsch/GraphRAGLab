"""Draw the figures of the README from ``results/metrics-test.md``.

Run ``uv run --group figures python scripts/figures.py`` after a new evaluation.
"""

import re
from pathlib import Path

import figkit
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results" / "metrics-test.md"
FIGURES = ROOT / "docs" / "figures"
NAMES = {
    "dense": "Dense (bge-m3)",
    "hybrid": "Hybrid",
    "graph": "Graph alone",
    "hybrid+graph": "Hybrid + graph",
}
GAIN = re.compile(r"([+-]\d\.\d+) \(([+-]\d\.\d+) to ([+-]\d\.\d+)\)")


def read_gains(table: str) -> dict[str, tuple[float, float, float]]:
    """Gain in nDCG@10 over BM25 with its interval, per method of the Markdown table."""
    gains = {}
    for line in table.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if match := GAIN.fullmatch(cells[-1]):
            value, low, high = (float(number) for number in match.groups())
            gains[cells[0]] = (value, low, high)
    if gains.keys() != NAMES.keys():
        msg = f"expected gains for {sorted(NAMES)}, found {sorted(gains)}"
        raise ValueError(msg)
    return gains


def draw_gains(theme: figkit.Theme) -> Figure:
    """The gain of every method over BM25 as an interval plot."""
    gains = read_gains(TABLE.read_text(encoding="utf-8"))
    figure, ax = plt.subplots(figsize=(6.4, 2.6))
    figkit.interval_plot(
        ax,
        [value for value, _, _ in gains.values()],
        [(low, high) for _, low, high in gains.values()],
        theme,
        names=[NAMES[method] for method in gains],
        fmt="{:+.3f}",
    )
    ax.axvline(0, color=theme.axis, linewidth=1, zorder=0)
    ax.set_xlabel("Gain in nDCG@10 over BM25")
    figkit.title(
        ax,
        "Fusion beats BM25, the graph adds nothing",
        theme,
        subtitle="SciFact test split, 300 queries, 95% bootstrap intervals",
    )
    return figure


if __name__ == "__main__":
    figkit.render(FIGURES, "gain", draw_gains)
