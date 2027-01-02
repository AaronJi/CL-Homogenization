"""Plot Stage 7 QA results, grouped by input and instruction mode.

Example (from the project root):
    python evaluation/plot_qa_global.py --setting evaluation/config_evaluation.yaml \
        --result_folder evaluation/qa/stage-7 --instruction_type instruction_standard --save --show

Omit --instruction_type to plot all configured QA instruction types.
PDFs go in the figures directory alongside stage-7.
Each experiment uses its own Stage 7 denominators. The two rings normalize
independently, over all evaluable Q1 pairs and over H cases, respectively.
"""
import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.pipeline import ConfigLoader, read_rows
from evaluation.prompts.qa_atomic import H_NAMES


METRICS = ("q1_paired_accuracy", "q1_answer_accuracy", "q1_partial_credit_score", "q1_graded_score")
DEFAULT_METRIC = "q1_partial_credit_score"
MODEL_NAMES = {
    "gemma-3-27b-it": "Gemma 3 27B",
    "gemma-4-31B-it": "Gemma 4 31B",
    "Mistral-Small-3.2-24B-Instruct-2506": "Mistral Small 3.2 24B",
    "Qwen3.8-27B": "Qwen3.8 27B",
    "Qwen3-32B": "Qwen3 32B",
    "Llama3.3-70B-instruct": "Llama 3.3 70B",
    "DeepSeek-V4.1-Flash-1214": "DeepSeek V4.1 Flash",
    "GPT6.3-Astra": "GPT6.3 Astra",
}
MARKERS = ("o", "D", "s", "^", "v", "h", "P", "*", "X", "p", "<", ">")
COLORS = ("#0072B2", "#008869", "#D45512", "#7951B0", "#A73351", "#BE8200",
          "#C05293", "#18354A", "#379AB2", "#736450")
INNER = {
    "P": ("Pass", "#20897C"),
    "H": ("Homogenization", "#D55437"),
    "O": ("Other Failures", "#537DB0"),
    "E": ("Content Errors", "#BCC9D8"),
}
OUTER = {
    "H1": (H_NAMES["H1"], "#A33728"),
    "H2": (H_NAMES["H2"], "#E66A14"),
    "H3": (H_NAMES["H3"], "#F2B641"),
    "H4": (H_NAMES["H4"], "#F39976"),
}
INK, MUTED = "#172D42", "#465C70"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.unicode_minus": False,
    "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white",
    "text.usetex": False,
}


@dataclass(frozen=True)
class Result:
    model: str
    q1: float
    q2: float
    groups: tuple[int, ...]
    subtypes: tuple[int, ...]

    @property
    def name(self):
        return MODEL_NAMES.get(self.model, self.model)


def experiments(setting):
    config = yaml.load(setting.read_text(encoding="utf-8-sig"), Loader=ConfigLoader)
    section = config.get("QA") if isinstance(config, dict) else None
    entries = section.get("exp_configs") if isinstance(section, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{setting}: expected a nonempty QA.exp_configs list")
    seen = set()
    for i, entry in enumerate(entries, 1):
        parts = [s.strip() for s in entry.split(",")] if isinstance(entry, str) else []
        if len(parts) != 3 or any(not s or "/" in s or "\\" in s for s in parts):
            raise ValueError(f"{setting}: invalid QA.exp_configs entry {i}: {entry!r}")
        stem = "__".join(parts).casefold()
        if stem in seen:
            raise ValueError(f"{setting}: duplicate experiment {entry!r}")
        seen.add(stem)
        yield tuple(parts)


def score(section, field):
    value = section[field]
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"expected {field} in [0, 1], got {value!r}")
    return value


def read_result(path, experiment, metric):
    rows = list(read_rows(path))
    if len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError(f"{path}: expected exactly one Stage 7 JSON object")
    row = rows[0]
    try:
        if row["task"] != "qa" or row["level"] != "global":
            raise ValueError("expected a global QA result")
        if row.get("q1_homogenization_types") != H_NAMES:
            raise ValueError("incompatible QA homogenization labels, regenerate Stage 7")
        actual = tuple(row["experiment"][k] for k in ("input_mode", "instruction_mode", "model_id"))
        if actual != experiment:
            raise ValueError(f"experiment {actual} does not match {experiment}")
        q1, q2 = row["qa_q1"], row["qa_q2"]
        counts = dict(q1["q1_group_counts"])
        # Stage 7 uses the historical code D. Only the plot calls this category O.
        if "D" in counts:
            if "O" in counts:
                raise ValueError("ambiguous Q1 groups D and O")
            counts["O"] = counts.pop("D")
        groups = tuple(counts[k] for k in INNER)
        subtypes = tuple(q1["q1_failure_type_counts"][k] for k in OUTER)
        if any(type(n) is not int or n < 0 for n in groups + subtypes):
            raise ValueError("expected nonnegative Q1 counts")
        if not sum(groups) or sum(groups) != q1["q1_evaluable_pairs"]:
            raise ValueError("invalid Q1 group total")
        if sum(subtypes) != counts["H"]:
            raise ValueError("H1-H4 counts do not sum to H")
        return Result(experiment[2], score(q1, metric), score(q2, "q2_accuracy"), groups, subtypes)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_groups(configs, folder, metric, instruction_type=None):
    groups = {}
    available = set()
    for exp in configs:
        available.add(exp[1])
        if instruction_type is not None and exp[1] != instruction_type:
            continue
        path = folder / ("__".join(exp) + ".jsonl")
        groups.setdefault(exp[:2], []).append(read_result(path, exp, metric))
    if not groups:
        raise ValueError(f"Unknown QA --instruction_type {instruction_type!r}. "
                         f"Available QA types: {', '.join(sorted(available))}")
    return groups


def label_points(ax, points):
    """Place direct labels without moving the data, including scores at zero."""
    ax.figure.canvas.draw()
    scale = ax.figure.dpi / 72
    obstacles = [Bbox.from_bounds(x - 6*scale, y - 6*scale, 12*scale, 12*scale)
                 for x, y in ax.transData.transform([xy for xy, _ in points])]
    for xy, label in points:
        text = ax.annotate(label, xy, xytext=(0, 0), textcoords="offset points", fontsize=12,
                           bbox=dict(facecolor="white", edgecolor="none", pad=.7))
        for dx, dy, ha, va in [(8, 0, "left", "center"), (-8, 0, "right", "center"),
                               (0, 8, "center", "bottom"), (0, -8, "center", "top"),
                               (8, -8, "left", "top"), (-8, -8, "right", "top"),
                               (8, 8, "left", "bottom"), (-8, 8, "right", "bottom")]:
            text.set(position=(dx, dy), ha=ha, va=va)
            box = text.get_window_extent().padded(1.5*scale)
            if (all(ax.bbox.contains(*p) for p in box.get_points())
                    and not any(box.overlaps(other) for other in obstacles)):
                obstacles.append(box)
                break
        else:
            # A legend also covers tied points and unusually long model names.
            for item in list(ax.texts):
                item.remove()
            ax.legend(loc="best", fontsize=11, borderaxespad=1.3, labelspacing=.2,
                      handletextpad=.5, framealpha=0.95)
            return


def scatter(plt, runs, styles):
    fig, ax = plt.subplots(figsize=(7.2, 4.25))
    fig.subplots_adjust(left=.115, right=.97, bottom=.155, top=.96)
    ax.set(xlim=(0, 50), ylim=(0, 100), xticks=range(0, 51, 10), yticks=range(0, 101, 20))
    ax.set_xlabel("Q1 Accuracy (%)", labelpad=7, fontsize=14)
    ax.set_ylabel("Q2 Accuracy (%)", labelpad=7, fontsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, labelsize=12)
    ax.grid(color="#DAE1E7", linewidth=.6)
    ax.set_axisbelow(True)
    # Equal observed scores for contextual adaptation (Q1) and factual QA (Q2).
    end = min(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, end], [0, end], linestyle="--", linewidth=1.1, color="gray", clip_on=True)
    points = []
    for run in runs:
        color, marker = styles[run.model]
        xy = (run.q1 * 100, run.q2 * 100)
        ax.scatter(*xy, color=color, marker=marker, s=165 if marker == "*" else 88,
                   edgecolors="white", linewidths=.7, zorder=3, clip_on=xy[0] > ax.get_xlim()[1], label=run.name)
        label = run.name if len(runs) > 1 else f"{run.name} ({xy[0]:.2f}%, {xy[1]:.2f}%)"
        points.append((xy, label))
    label_points(ax, points)
    # Rotate in data coordinates so the label follows the line as the window resizes.
    ax.text(end/2, end/2 + 1.5, "Score Parity (y=x)", color="#555555", fontsize=12,
            ha="center", va="bottom", rotation=45, rotation_mode="anchor", transform_rotates_text=True,
            bbox=dict(facecolor="white", edgecolor="none", pad=.8))
    return fig


def draw_ring(ax, counts, categories, radius, width):
    if not sum(counts):
        return
    # Exclude zero sectors to avoid creating spurious white seams.
    slices = [(n, color) for n, (_, color) in zip(counts, categories.values()) if n]
    ax.pie([n for n, _ in slices], colors=[c for _, c in slices], radius=radius,
           startangle=90, counterclock=False, normalize=True,
           wedgeprops=dict(width=width, edgecolor="white", linewidth=.55))


def panel(ax, run):
    draw_ring(ax, run.groups, INNER, .795, .355)
    draw_ring(ax, run.subtypes, OUTER, 1, .175)
    ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), aspect="equal")
    ax.set_axis_off()
    ax.set_title(run.name, fontsize=10.5, fontweight="bold", pad=3)
    h, total = sum(run.subtypes), sum(run.groups)
    ax.text(0, .09, f"{100*h/total:.1f}%", fontsize=11, fontweight="bold", ha="center", va="center")
    ax.text(0, -.14, "H Rate", fontsize=8.5, color=MUTED, ha="center", va="center")


def legend(ax, categories, heading):
    ax.set_axis_off()
    ax.text(0, .89, heading, fontsize=10.5, fontweight="bold", transform=ax.transAxes)
    for i, (code, (label, color)) in enumerate(categories.items()):
        y = .687 - i*.202
        ax.add_patch(Rectangle((0, y-.056), .031, .112, transform=ax.transAxes, color=color, lw=0))
        ax.text(.047, y, code, fontsize=9.5, fontweight="bold", va="center", transform=ax.transAxes)
        ax.text(.135, y, label, fontsize=9.5, va="center", transform=ax.transAxes)


def composition(plt, runs):
    cols = min(4, len(runs))
    rows = math.ceil(len(runs) / cols)
    if cols == 1:
        fig = plt.figure(figsize=(7.6, 3.4))
        panel(fig.add_axes([.02, .055, .38, .82]), runs[0])
        legends = [fig.add_axes([.435, y, .56, .43]) for y in (.54, .04)]
    else:
        row_height = 2.54
        height = row_height*rows + 1.62
        fig = plt.figure(figsize=(max(8.75, 2.56*cols), height))
        for i, run in enumerate(runs):
            row, col = divmod(i, cols)
            width = 2.12
            center = (col+.5)/cols
            panel(fig.add_axes([center-width/fig.get_figwidth()/2, 1-(.35+row_height*row+width)/height,
                                width/fig.get_figwidth(), width/height]), run)
        legends = [fig.add_axes([x, .08/height, .46, 1.39/height]) for x in (.025, .535)]
    legend(legends[0], INNER, "Inner ring  |  All Q1 pairs (%)")
    legend(legends[1], OUTER, "Outer ring  |  Homogenization cases (%)")
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--setting", required=True, type=Path, help="YAML file containing QA.exp_configs")
    parser.add_argument("--result_folder", required=True, type=Path, help="Stage 7 JSONL directory")
    parser.add_argument("--Q1_metric", choices=METRICS, default=DEFAULT_METRIC, help="Figure 1 horizontal metric")
    parser.add_argument("--instruction_type", help="Only plot this exact QA instruction mode (default: all)")
    parser.add_argument("--show", action="store_true", help="Open the figures in Matplotlib")
    parser.add_argument("--save", action="store_true", help="Save PDFs in the figures directory alongside stage-7")
    args = parser.parse_args(argv)
    folder = args.result_folder
    if not folder.exists() and folder.parent.name == "qa":
        folder = folder.parent.with_name("QA") / folder.name
    try:
        configs = list(experiments(args.setting))
        groups = load_groups(configs, folder, args.Q1_metric, args.instruction_type)
        if args.save:
            figure_folder = folder.resolve().parent / "figures"
            figure_folder.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    runs = [r for group in groups.values() for r in group]
    if not (args.show or args.save):
        print(f"Validated {len(runs)} results. Use --show or --save to plot them.")
        return
    if not args.show:
        mpl.use("Agg")
    from matplotlib import pyplot as plt

    # Filtering must not change a model's marker or color.
    models = dict.fromkeys(exp[2] for exp in configs)
    styles = {m: (COLORS[i % len(COLORS)], MARKERS[i % len(MARKERS)]) for i, m in enumerate(models)}
    with mpl.rc_context(STYLE):
        figures = []
        for (mode, instruction), group in groups.items():
            prefix = f"{mode}__{instruction}"
            for index, figure in enumerate((scatter(plt, group, styles), composition(plt, group)), 1):
                figures.append(figure)
                name = f"{prefix}_figure-{index}"
                figure.canvas.manager.set_window_title(name)
                if args.save:
                    target = figure_folder / (name + ".pdf")
                    figure.savefig(target, bbox_inches="tight", pad_inches=.08)
                    print(f"Saved {target}")
        if args.show:
            plt.show()
        for figure in figures:
            plt.close(figure)


if __name__ == "__main__":
    main()
