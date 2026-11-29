"""Render the benchmark figures from the saved metrics table."""

import csv
from dataclasses import dataclass
from pathlib import Path

METHOD_NAMES = {"b0": "B0", "b1": "B1", "b2": "B2", "m1": "M1",
                "m2": "M2", "m3": "M3", "b2-enriched": "B2 + notes"}
COLORS = {"b0": "#536584", "b1": "#a35825", "b2": "#126da5", "m1": "#a34e71",
          "m2": "#187d70", "m3": "#73529b", "b2-enriched": "#28777d"}


@dataclass(frozen=True)
class Result:
    method: str
    k: int | None
    accuracy: float
    recall: float | None
    prompt_tokens: float
    unsupported_assigned_tool: int
    supported_abstentions: int

    @property
    def label(self) -> str:
        label = METHOD_NAMES.get(self.method, self.method)
        return f"{label} · k={self.k}" if self.k is not None else label

    @property
    def color(self) -> str:
        return COLORS.get(self.method, "#58677d")


def load_results(path: Path) -> tuple[list[Result], dict[str, int]]:
    with path.open(encoding="utf-8", newline="") as file:
        records = list(csv.DictReader(file))
    if not records:
        raise ValueError(f"No result rows in {path}")
    try:
        counts = {key: int(records[0][key]) for key in ("queries", "supported", "unsupported")}
        if any(int(row[key]) != count for row in records for key, count in counts.items()):
            raise ValueError("Configurations must describe the same evaluation dataset")
        results = [
            Result(method=row["method"], k=int(row["k"]) if row["k"] else None,
                   accuracy=float(row["accuracy"]),
                   recall=float(row["recall_at_k"]) if row["recall_at_k"] else None,
                   prompt_tokens=float(row["mean_prompt_tokens"]),
                   unsupported_assigned_tool=int(row["unsupported_assigned_tool"]),
                   supported_abstentions=int(row["no_tool_fp"]))
            for row in records
        ]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid evaluation metrics in {path}") from exc
    return results, counts


def render_figures(results_dir: Path) -> list[Path]:
    try:
        import matplotlib
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.ticker import NullFormatter, PercentFormatter, ScalarFormatter
    except ImportError:
        raise ValueError("Plotting requires Matplotlib. Install the 'plots' extra.") from None

    results, counts = load_results(results_dir / "metrics.csv")
    output = results_dir / "figures"
    output.mkdir(parents=True, exist_ok=True)
    written = []
    positions = range(len(results))
    labels = [row.label for row in results]

    def create(size):
        figure = Figure(figsize=size, layout="constrained")
        FigureCanvasAgg(figure)
        return figure

    def save(figure, name):
        path = output / name
        figure.savefig(path, dpi=170, facecolor="white")
        written.append(path)

    style = {
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": "#162841",
        "axes.labelcolor": "#24374e", "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "grid.color": "#dce4ed", "grid.linewidth": 0.75,
    }
    with matplotlib.rc_context(style):
        figure = create((12.3, 6.2))
        axes = figure.subplots(1, 2, sharey=True)
        for ax, field, title in zip(
            axes, ("accuracy", "recall"),
            (f"Selection accuracy · {counts['queries']} queries",
             f"Retrieval recall · {counts['supported']} supported queries"),
            strict=True,
        ):
            for pos, row in enumerate(results):
                value = getattr(row, field)
                if value is None:
                    ax.text(0.02, pos, "—", va="center", color="#546781")
                    continue
                ax.barh(pos, value, height=0.56, color=row.color)
                ax.text(value + 0.012, pos, f"{value:.2%}", va="center", fontsize=9)
            ax.set(xlim=(0, 1.13), xticks=[0, .25, .5, .75, 1], title=title)
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.xaxis.grid(True)
        axes[0].set(yticks=positions, yticklabels=labels)
        axes[0].invert_yaxis()
        save(figure, "accuracy_and_recall.png")

        figure = create((12.3, 5.9))
        axes = figure.subplots(1, 2, sharey=True)
        max_errors = max(max(row.unsupported_assigned_tool, row.supported_abstentions) for row in results)
        for ax, field, title, color in (
            (axes[0], "unsupported_assigned_tool",
             f"Unsupported requests assigned a tool · out of {counts['unsupported']}", "#a34e60"),
            (axes[1], "supported_abstentions",
             f"Supported requests returned NONE · out of {counts['supported']}", "#276ea0"),
        ):
            values = [getattr(row, field) for row in results]
            ax.barh(positions, values, height=0.56, color=color)
            for pos, value in enumerate(values):
                ax.text(value + 0.18, pos, str(value), va="center", fontsize=9)
            ax.set(xlim=(0, max_errors + 2), xlabel="Queries", title=title)
            ax.locator_params(axis="x", integer=True)
            ax.xaxis.grid(True)
        axes[0].set(yticks=positions, yticklabels=labels)
        axes[0].invert_yaxis()
        save(figure, "abstention_errors.png")

        figure = create((10.2, 5.65))
        ax = figure.subplots()
        markers = {None: "D", 3: "o", 5: "s"}
        offsets = {
            ("b0", None): (-10, 9), ("b1", 3): (9, -11), ("b1", 5): (9, 6),
            ("b2", 3): (-9, 13), ("b2", 5): (-11, 12),
            ("m1", 3): (9, 10), ("m1", 5): (9, -7),
            ("m2", 3): (9, -10), ("m2", 5): (9, -13),
            ("m3", 3): (9, -11), ("m3", 5): (9, -12),
            ("b2-enriched", 3): (9, 9), ("b2-enriched", 5): (9, 10),
        }
        for row in results:
            x, y = row.prompt_tokens, row.accuracy
            ax.scatter(x, y, color=row.color, marker=markers.get(row.k, "o"), s=46, zorder=3)
            dx, dy = offsets.get((row.method, row.k), (8, 8))
            ax.annotate(METHOD_NAMES.get(row.method, row.method), (x, y),
                        xytext=(dx, dy), textcoords="offset points",
                        ha="right" if dx < 0 else "left", va="center", fontsize=9)
        minimum = min(row.prompt_tokens for row in results)
        maximum = max(row.prompt_tokens for row in results)
        ax.set(xscale="log", xlim=(minimum / 1.3, maximum * 1.25),
               ylim=(max(0, min(row.accuracy for row in results) - .03), 1.005),
               title="Selection accuracy versus input token usage",
               xlabel="Mean DeepSeek-reported input tokens per query (log scale)",
               ylabel="Selection accuracy")
        ticks = [value for value in (200, 300, 500, 800, 1200) if minimum / 1.3 <= value <= maximum * 1.25]
        if ticks:
            ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(True)
        ax.legend(handles=[
            Line2D([], [], linestyle="none", color="#52647f", marker=marker, label=label)
            for marker, label in (("D", "All tools"), ("o", "k=3"), ("s", "k=5"))
        ], loc="lower right", frameon=False, ncol=3)
        save(figure, "accuracy_vs_input_tokens.png")

    return written
