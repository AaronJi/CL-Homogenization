"""Plot Stage 7 summarization results by input mode and instruction type.

    python evaluation/plot_summarization_global.py --setting evaluation/config_evaluation.yaml \
        --result_folder evaluation/summarization/stage-7 --instruction_type instruction_full --save

Read the configured JSONL files in YAML order. Use the common comparison when
it matches the whole group and its input hashes. Without a matching comparison,
use the individual models' denominators. PDFs go alongside stage-7 in figures/.
"""
import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.patches import Rectangle
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.pipeline import ConfigLoader, EXPERIMENT_FIELDS, file_hash, read_json, read_rows
from evaluation.summary_metrics import CASE_GROUPS, CASE_NAMES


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
          "#C05293", "#18354A", "#379AB2", "#736450", "#5B69B8", "#A34918")
INNER = {"P": "#20897C", "H": "#D55437", "O": "#537DB0", "E": "#BCC9D8"}
OUTER = {"H1": "#A33728", "H2": "#F2B641"}
INK, MUTED = "#172D42", "#465C70"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": MUTED, "axes.linewidth": .8,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.unicode_minus": False,
    "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white",
    "text.usetex": False, "text.parse_math": False,
}


@dataclass(frozen=True)
class Result:
    model: str
    dpr: float
    factual_f1: float
    groups: tuple[int, ...]
    subtypes: tuple[int, ...]

    @property
    def name(self):
        return MODEL_NAMES.get(self.model, self.model)


def experiments(setting):
    config = yaml.load(setting.read_text(encoding="utf-8-sig"), Loader=ConfigLoader)
    section = config.get("summarization") if isinstance(config, dict) else None
    entries = section.get("exp_configs") if isinstance(section, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{setting}: expected a nonempty summarization.exp_configs list")
    seen = set()
    for i, entry in enumerate(entries, 1):
        parts = tuple(s.strip() for s in entry.split(",")) if isinstance(entry, str) else ()
        if len(parts) != 3 or any(not s or "/" in s or "\\" in s for s in parts):
            raise ValueError(f"Invalid summarization.exp_configs entry {i}: {entry!r}")
        stem = "__".join(parts).casefold()
        if stem in seen:
            raise ValueError(f"Duplicate experiment {entry!r}")
        seen.add(stem)
        yield parts


def _check_header(row, level):
    if row["task"] != "summarization" or row["level"] != level:
        raise ValueError(f"expected a {level} summarization result")
    taxonomy = row["case_taxonomy"]
    if taxonomy["groups"] != CASE_GROUPS or taxonomy["types"] != CASE_NAMES:
        raise ValueError("incompatible summarization case definitions, regenerate Stage 7")


def _result(model, row):
    scores, joint = row["summarization"], row["summarization_joint"]
    for metric in ("dpr", "factual_f1"):
        value = scores[metric]
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{model}: expected {metric} in [0, 1], got {value!r}")
    groups, cases = joint["case_group_counts"], joint["case_type_counts"]
    if set(groups) != set(INNER) or set(cases) != set(CASE_NAMES):
        raise ValueError(f"{model}: unexpected case codes")
    if any(type(v) is not int or v < 0 for v in (*groups.values(), *cases.values())):
        raise ValueError(f"{model}: expected nonnegative integer counts")
    if not sum(groups.values()) or sum(groups.values()) != joint["joint_evaluable_points"]:
        raise ValueError(f"{model}: invalid total number of joint judgments")
    for code in INNER:
        if sum(n for k, n in cases.items() if k.startswith(code)) != groups[code]:
            raise ValueError(f"{model}: inconsistent {code} count")
    return Result(model, scores["dpr"], scores["factual_f1"],
                  tuple(groups[k] for k in INNER), tuple(cases[k] for k in OUTER))


def _load_group(folder, mode, models):
    prefix = "__".join(mode)
    individual, paths = [], {}
    for model in models:
        path = folder / f"{prefix}__{model}.jsonl"
        paths[model] = path
        try:
            row, = read_rows(path)
            _check_header(row, "global")
            if tuple(row["experiment"][k] for k in EXPERIMENT_FIELDS) != (*mode, model):
                raise ValueError("experiment does not match filename")
            individual.append(_result(model, row))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc

    comparison = folder / "_comparison" / f"{prefix}.json"
    if comparison.is_file():
        try:
            common = read_json(comparison)
            _check_header(common, "common")
            if (common["input_mode"], common["instruction_mode"]) != mode:
                raise ValueError("comparison does not match input and instruction mode")
            if set(common["models"]) == set(models):
                hashes = {entry["model_id"]: entry["sha256"] for entry in common["inputs"]}
                if hashes != {m: file_hash(path) for m, path in paths.items()}:
                    raise ValueError("stale comparison, regenerate it from the current Stage 7 files")
                results = [_result(m, common["models"][m]) for m in models]
                if len({sum(r.groups) for r in results}) != 1:
                    raise ValueError("different numbers of joint judgments in a common comparison")
                print(f"{prefix}: common sample, {common['common_counts']['core_pairs']} score pairs, "
                      f"{sum(results[0].groups)} joint judgments per model")
                return results
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{comparison}: {exc}") from exc
    print(f"{prefix}: using individual Stage 7 files (no comparison for this model set)")
    return individual


def load_groups(configs, folder, instruction_type=None):
    groups, available = {}, set()
    for mode, instruction, model in configs:
        available.add(instruction)
        if instruction_type is None or instruction_type == instruction:
            groups.setdefault((mode, instruction), []).append(model)
    if not groups:
        raise ValueError(f"Unknown --instruction_type {instruction_type!r}. "
                         f"Available summarization types: {', '.join(sorted(available))}")
    return {key: _load_group(folder, key, models) for key, models in groups.items()}


def scatter(plt, runs, styles):
    fig, ax = plt.subplots(figsize=(7.75, 6.35))
    fig.subplots_adjust(left=.125, right=.97, bottom=.135, top=.96)
    ax.set(xlim=(0, 50), ylim=(0, 100), xticks=range(0, 51, 10), yticks=range(0, 101, 20))
    ax.set_xlabel("DPR (%)", fontsize=17, labelpad=7)
    ax.set_ylabel("Factual F1 (%)", fontsize=17, labelpad=7)
    ax.tick_params(length=4, labelsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#DAE1E7", linewidth=.6)
    ax.plot([0, 50], [0, 50], linestyle="--", color="gray", linewidth=1.15)
    ax.text(21, 22.5, "Score Parity (y=x)", color="#555555", fontsize=14, ha="center", va="bottom",
            rotation=45, rotation_mode="anchor", transform_rotates_text=True)
    for run in runs:
        color, marker = styles[run.model]
        ax.scatter(100*run.dpr, 100*run.factual_f1, marker=marker, color=color, label=run.name,
                   s=165 if marker == "*" else 85, edgecolors="white", linewidths=.7,
                   clip_on=run.dpr > .5, zorder=3)
    location = "lower right" if all(r.factual_f1 > .35 or r.dpr < .31 for r in runs) else "best"
    ax.legend(loc=location, fontsize=12.5, handlelength=1.1, handletextpad=.4,
              labelspacing=.13, borderpad=.2, borderaxespad=.45, edgecolor="none", framealpha=.97)
    return fig


def _ring(ax, counts, colors, radius, width):
    sectors = [(n, color) for n, color in zip(counts, colors.values(), strict=True) if n]
    if sectors:
        ax.pie([n for n, _ in sectors], colors=[color for _, color in sectors],
               radius=radius, startangle=90, counterclock=False, normalize=True,
               wedgeprops=dict(width=width, edgecolor="white", linewidth=.65))


def _panel(ax, run):
    _ring(ax, run.groups, INNER, .78, .355)
    _ring(ax, run.subtypes, OUTER, 1., .185)
    ax.set(xlim=(-1.07, 1.07), ylim=(-1.07, 1.07), aspect="equal")
    ax.set_axis_off()
    ax.set_title(run.name, fontsize=11, fontweight="bold", pad=4)
    h = sum(run.subtypes)
    ax.text(0, .075, f"{100*h/sum(run.groups):.1f}%", fontsize=11.5, fontweight="bold",
            ha="center", va="center")
    ax.text(0, -.145, "H Rate", fontsize=8.5, color=MUTED, ha="center", va="center")
    if h:
        for x, code, count in zip((-.52, .52), OUTER, run.subtypes, strict=True):
            ax.text(x, -1.16, f"{code}  {100*count/h:.1f}%", ha="center", va="center", fontsize=9)


def _legend(ax, heading, colors, names, positions):
    ax.set_axis_off()
    ax.text(.012, .5, heading, transform=ax.transAxes, va="center", fontsize=10.5, fontweight="bold")
    for x, (code, color) in zip(positions, colors.items(), strict=True):
        ax.add_patch(Rectangle((x, .28), .015, .44, transform=ax.transAxes, color=color, lw=0))
        ax.text(x + .022, .5, code, transform=ax.transAxes, va="center", fontsize=10, fontweight="bold")
        ax.text(x + (.048 if len(code) == 1 else .059), .5, names[code],
                transform=ax.transAxes, va="center", fontsize=10)


def composition(plt, runs):
    cols = min(4, len(runs))
    rows = math.ceil(len(runs)/cols)
    width, pitch = 10.4, 2.82
    height = rows*pitch + .88
    fig = plt.figure(figsize=(width, height))
    for i, run in enumerate(runs):
        row, col = divmod(i, cols)
        size = 2.12
        x = (col + .5)/cols - size/(2*width)
        y = 1 - (.33 + pitch*row + size)/height
        _panel(fig.add_axes([x, y, size/width, size/height]), run)
    inner = fig.add_axes([.01, .44/height, .98, .35/height])
    outer = fig.add_axes([.01, .065/height, .98, .35/height])
    _legend(inner, "Inner ring  /  All cases", INNER, CASE_GROUPS, (.244, .377, .607, .803))
    _legend(outer, "Outer ring  /  H cases", OUTER, CASE_NAMES, (.244, .607))
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--setting", required=True, type=Path, help="YAML containing summarization.exp_configs")
    parser.add_argument("--result_folder", required=True, type=Path, help="Summarization Stage 7 directory")
    parser.add_argument("--instruction_type", help="Exact instruction mode (default: all configured modes)")
    parser.add_argument("--show", action="store_true", help="Display both figures in Matplotlib")
    parser.add_argument("--save", action="store_true", help="Save vector PDFs in the sibling figures directory")
    args = parser.parse_args(argv)
    try:
        configs = list(experiments(args.setting))
        groups = load_groups(configs, args.result_folder, args.instruction_type)
        if args.save:
            output = args.result_folder.resolve().parent / "figures"
            output.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if not (args.show or args.save):
        print("Validated inputs. Use --show or --save to plot.")
        return
    if not args.show:
        mpl.use("Agg")
    from matplotlib import pyplot as plt

    models = dict.fromkeys(exp[2] for exp in configs)
    styles = {m: (COLORS[i % len(COLORS)], MARKERS[i % len(MARKERS)]) for i, m in enumerate(models)}
    with mpl.rc_context(STYLE):
        figures = []
        try:
            for (mode, instruction), runs in groups.items():
                for index, fig in enumerate((scatter(plt, runs, styles), composition(plt, runs)), 1):
                    figures.append(fig)
                    name = f"{mode}__{instruction}_figure-{index}"
                    fig.canvas.manager.set_window_title(name)
                    if args.save:
                        target = output / (name + ".pdf")
                        fig.savefig(target, bbox_inches="tight", pad_inches=.08)
                        print(f"Saved {target}")
            if args.show:
                plt.show()
        finally:
            for fig in figures:
                plt.close(fig)


if __name__ == "__main__":
    main()
