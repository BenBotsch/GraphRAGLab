"""Draw the figures of the README from the files in ``results/``.

Run ``uv run --group figures python scripts/figures.py`` after a new evaluation.
"""

import json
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
    """The gain of every method over BM25 on SciFact as an interval plot."""
    return _gain_figure(
        theme,
        TABLE,
        "Fusion beats BM25, the graph adds nothing",
        "SciFact test split, 300 queries, 95% bootstrap intervals",
    )


def draw_multihop(theme: figkit.Theme) -> Figure:
    """The same plot for the multi-hop questions of HotpotQA."""
    return _gain_figure(
        theme,
        ROOT / "results" / "metrics-hotpot.md",
        "Dense search leads on multi-hop questions",
        "HotpotQA sample, 500 questions, 95% bootstrap intervals",
    )


def draw_answers(theme: figkit.Theme) -> Figure:
    """F1 of the answers: one search against the agent."""
    path = ROOT / "results" / "answers-hotpot.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    figure, ax = plt.subplots(figsize=(6.4, 2.2))
    figkit.interval_plot(
        ax,
        [row["f1"] for row in rows.values()],
        [tuple(row["f1_interval"]) for row in rows.values()],
        theme,
        names=[name.capitalize() for name in rows],
        fmt="{:.2f}",
    )
    ax.set_xlabel("F1 of the short answer")
    figkit.title(
        ax,
        "The agent does not beat one larger search",
        theme,
        subtitle="HotpotQA sample, 100 questions, qwen3:8b, 95% bootstrap intervals",
    )
    return figure


def _gain_figure(theme: figkit.Theme, table: Path, heading: str, subtitle: str) -> Figure:
    gains = read_gains(table.read_text(encoding="utf-8"))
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
    figkit.title(ax, heading, theme, subtitle=subtitle)
    return figure


if __name__ == "__main__":
    figkit.render(FIGURES, "gain", draw_gains)
    figkit.render(FIGURES, "multihop", draw_multihop)
    figkit.render(FIGURES, "answers", draw_answers)
