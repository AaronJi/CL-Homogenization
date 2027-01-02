"""Plot Summarization H1 rates, ordered language preferences and BT ranks.

    python evaluation/plot_summarization_language.py --setting evaluation/config_evaluation.yaml \
        --result_folder evaluation/summarization/stage-7 --model all --top 20 --show --save

Stage 7 supplies the cohort and published counts. The sibling stage-6 files
identify the dominant source and actual input order for each difference point.
When a matching Stage 7 comparison exists, keep its common joint cohort even
for single-model plots. Otherwise use each selected model's complete pairs.

--top counts distinct ordered H1 points across models. The figures show the
same languages. Rates pool model judgments, while the position-adjusted BT
fit gives each ordered point unit weight and uses all opposing languages.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import pipeline as p
from evaluation.plot_qa_language import (
    BLUE, GRID, TEAL, Counts, LanguageData, _cell, _table, ranking,
)
from evaluation.plot_summarization_global import (
    INK, MODEL_NAMES, MUTED, STYLE, _check_header, experiments,
)
from evaluation.summarization_global import index_pairs, joint_points, joint_summary


@dataclass(frozen=True)
class Judgment:
    point_id: tuple
    first: str
    second: str
    winner: str | None  # Position in the input, X for first and Y for second.
    label: str


def _check_counts(pairs, keys, published, name):
    actual = joint_summary(t.label for key in keys for t in pairs[key])
    for field in ("joint_evaluable_points", "case_type_counts", "one_sided_bias_counts"):
        if actual[field] != published[field]:
            raise ValueError(f"{name}: Stage 6 and Stage 7 disagree on {field}")


def _read_model(folder, config, signatures):
    path = folder / ("__".join(config) + ".jsonl")
    summary, = p.read_rows(path)
    _check_header(summary, "global")
    if tuple(summary["experiment"][k] for k in p.EXPERIMENT_FIELDS) != config:
        raise ValueError(f"{path}: experiment does not match filename")
    source = folder.parent / "stage-6" / path.name
    manifest = p.manifest_path(path)
    if manifest.is_file():
        dependency = p.read_json(manifest)["dependencies"]["inputs"]["input"]
        if p.file_hash(source) != dependency["sha256"]:
            raise ValueError(f"{path}: Stage 6 has changed since Stage 7")
    groups = index_pairs(p.read_rows(source), summary["experiment"], summary["coverage"]["samples"])
    pairs = {}
    for key, orders in groups.items():
        if not joint_points(orders):
            continue
        pairs[key] = []
        for order, row in orders.items():
            meta = row["sample_metadata"]
            x, y = meta["language_pair"]
            if x == y:
                raise ValueError(f"{source}: expected two different languages for {key}")
            points = row["summarization_joint"]["joint"]
            signature = (meta["ordered_article_ids"], x, y, meta.get("shared_context_sha256"),
                         row["shared_reference"].get("reference_hash"), sorted(t["difference_id"] for t in points))
            if signatures.setdefault((key, order), signature) != signature:
                raise ValueError(f"{source}: inconsistent sources or difference points for {key} {order}")
            first, second = (x, y) if order == "XY" else (y, x)
            for point in points:
                # Stage 6 keeps source X fixed even when it appears second.
                side = point["dominant_side"]
                position = None if side is None else ("X" if side == order[0] else "Y")
                uid = (*key, point["difference_id"], order)
                pairs[key].append(Judgment(uid, first, second, position, point["joint_conflict_cate"]))
    _check_counts(pairs, pairs, summary["summarization_joint"], path)
    return pairs


def _comparison(folder, configs):
    mode = configs[0][:2]
    path = folder / "_comparison" / ("__".join(mode) + ".json")
    if not path.is_file():
        return None
    common = p.read_json(path)
    if set(common["models"]) != {c[2] for c in configs}:
        return None
    _check_header(common, "common")
    if (common["input_mode"], common["instruction_mode"]) != mode:
        raise ValueError(f"{path}: comparison does not match the configured experiment")
    hashes = {entry["model_id"]: entry["sha256"] for entry in common["inputs"]}
    if hashes != {c[2]: p.file_hash(folder / ("__".join(c) + ".jsonl")) for c in configs}:
        raise ValueError(f"{path}: stale comparison, regenerate it from the current Stage 7 files")
    return common


def _add(data, t):
    # One exposure per participating language, but only one ordered matrix cell.
    cell = data.pairs[t.first, t.second]
    for stats, pos in ((data.languages[t.first], "X"), (data.languages[t.second], "Y"), (cell, "X")):
        stats.evaluable += 1
        if t.winner is not None:
            stats.h1 += 1
            stats.questions.add(t.point_id)
            stats.votes[pos, t.winner] += 1
    if t.winner is not None:
        data.matches.append((t.first, t.second, int(t.winner == "X"), t.point_id, t.point_id[0]))


def load_group(folder, configs, model="all"):
    """Apply the same optional common-pair intersection as the global figures."""
    common = _comparison(folder, configs)
    signatures = {}
    runs = {c[2]: _read_model(folder, c, signatures) for c in configs
            if common or model in ("all", c[2])}
    if common:
        shared = sorted(set.intersection(*(set(pairs) for pairs in runs.values())))
        if p.digest(shared) != common["common_id_sha256"]["joint_pairs"]:
            raise ValueError("Stage 6 joint pairs disagree with the Stage 7 comparison")
    data = LanguageData()
    for name, pairs in runs.items():
        if model not in ("all", name):
            continue
        keys = shared if common else pairs
        if common:
            _check_counts(pairs, keys, common["models"][name]["summarization_joint"], name)
        for key in keys:
            for item in pairs[key]:
                _add(data, item)
    if not data.languages:
        raise ValueError("No eligible Summarization pairs with both input orders")
    cohort = f"{len(shared)} shared article pairs" if common else "individual Stage 7 cohorts"
    total = sum(c.evaluable for c in data.pairs.values())
    print(f"{'__'.join(configs[0][:2])} / {model}: {cohort}, {len(data.languages)} languages, "
          f"{len(data.matches):,} H1 cases in {total:,} judgments")
    return data


def by_dominance(data, selected):
    def key(lang):
        share = data.languages[lang].share(False)
        return share is None, -(share or 0), lang
    return sorted(selected, key=key)


def profiles(plt, data, selected, scope):
    order = by_dominance(data, selected)
    rates = [data.languages[lang].rate for lang in order]
    shares = [data.languages[lang].share(False) for lang in order]
    notes = [
        "H1 Rate measures how often both summaries retain only one perspective on a difference point.",
        "Dominance Share measures how often that perspective comes from the indicated language among its H1 cases.",
    ]
    if None in shares:
        notes.append("n/a indicates that the language has no H1 cases.")
    fig, ax = _table(plt, len(order), "One-sided homogenization by language", scope, notes)
    _cell(ax, 4, -1.45, "Language", weight="bold")
    for i, lang in enumerate(order):
        _cell(ax, 4, i, lang.upper(), weight="bold")
    cap = .5 if max(rates) <= .5 else 1
    for x, limit, color, title, values in (
        (12, cap, BLUE, "H1 Rate", rates), (57, 1, TEAL, "Dominance Share", shares),
    ):
        width = 33
        _cell(ax, x + width / 2, -1.83, title, weight="bold", color=color, fontsize=11)
        steps = 5 if limit == .5 else 4
        for j in range(steps + 1):
            tick = x + width * j / steps
            _cell(ax, tick, -1, f"{limit*j/steps:.0%}", fontsize=8.5, color=MUTED)
            if values is shares and j == 2:
                ax.vlines(tick, -.5, len(order) - .5, color=INK, ls="--", lw=.85, zorder=3)
            else:
                ax.vlines(tick, -.5, len(order) - .5, color=GRID, lw=.6, zorder=-1)
        for i, value in enumerate(values):
            if value is not None:
                ax.barh(i, width * value / limit, height=.56, left=x, color=color)
            label = "n/a" if value is None else f"{value:.1%}"
            ax.text(x + width + 7.6, i, label, ha="right", va="center")
    return fig


def matrix(plt, data, selected, scope):
    """Row X is first and column Y is second. Reversed inputs have their own cell."""
    order = by_dominance(data, selected)
    n = len(order)
    if n == 1:
        fig = plt.figure(figsize=(8.5, 1.55))
        fig.text(.025, .75, "H1 cases favoring the first language", fontsize=15, weight="bold")
        fig.text(.025, .50, scope, color=MUTED)
        fig.text(.025, .17, f"Only {order[0].upper()} selected. A comparison requires at least two languages.")
        return fig
    size = max(3, .46 * n)
    w, h = max(7.6, size + .8), size + 2.22
    fig = plt.figure(figsize=(w, h))
    fig.text(.023, 1-.34/h, "H1 cases favoring the first language", fontsize=15, weight="bold")
    fig.text(.023, 1-.61/h, scope, fontsize=9.5, color=MUTED)
    fig.text(.023, 1-.89/h, "Rows show the first article's language (X). Columns show the second article's language (Y).",
             fontsize=9.5)
    ax = fig.add_axes([.5 + (.15-size/2)/w, .94/h, size/w, size/h],
                      xlim=(-.5, n-.5), ylim=(n-.5, -.5), frameon=False)
    codes = [lang.upper() for lang in order]
    ax.set_xticks(range(n), codes, weight="bold")
    ax.set_yticks(range(n), codes, weight="bold")
    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=5, labelsize=9)
    cmap = LinearSegmentedColormap.from_list("share", ["#DDF3FC", "#95CFE2", "#4299BE", "#1A628D", "#092F54"])
    for i, row in enumerate(order):
        for j, col in enumerate(order):
            cell = data.pairs.get((row, col), Counts())
            value = cell.share(False)
            if value is None:
                fill = "#CBD4DE" if i == j else ("#E3E9EF" if cell.evaluable else "#F2F5F8")
            else:
                fill = cmap(value)
            ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, facecolor=fill, ec="white", lw=1))
            if value is not None:
                color = "white" if value >= .55 else "#092233"
                label = f"{100*value:.1f}".removesuffix(".0") + "%"
                _cell(ax, j, i-.15, label, fontsize=8, color=color, weight="bold")
                _cell(ax, j, i+.20, f"{cell.votes['X','X']}/{cell.h1}", fontsize=7, color=color)
            elif cell.evaluable:
                _cell(ax, j, i, "-", fontsize=14, color=MUTED)
    key = fig.add_axes([.42/w, .49/h, 2.55/w, .13/h])
    cb = fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap), cax=key, orientation="horizontal")
    cb.set_ticks([0, .25, .5, .75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
    cb.outline.set_visible(False)
    key.tick_params(length=0, pad=4, labelsize=8.5)
    fig.text(3.35/w, .54/h, "Counts show cases favoring X / all H1 cases in this order.", fontsize=9, color=MUTED)
    fig.text(3.35/w, .26/h, "Blank cells have no data. A dash indicates no H1 cases.", fontsize=9, color=MUTED)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--setting", required=True, type=Path, help="YAML containing summarization.exp_configs")
    parser.add_argument("--result_folder", required=True, type=Path, help="Stage 7 directory alongside stage-6")
    parser.add_argument("--model", default="all", help="Configured model ID or all (default)")
    parser.add_argument("--top", type=int, help="Show the K languages in the most distinct ordered H1 points")
    parser.add_argument("--show", action="store_true", help="Display the figures in Matplotlib")
    parser.add_argument("--save", action="store_true", help="Save PDFs in the sibling figures directory")
    args = parser.parse_args(argv)
    if args.top is not None and args.top < 1:
        parser.error("--top must be a positive integer")
    groups = defaultdict(list)
    try:
        configs = list(experiments(args.setting))
        models = sorted({c[2] for c in configs})
        if args.model != "all" and args.model not in models:
            parser.error(f"unknown --model {args.model!r}. Choose from all, {', '.join(models)}")
        for config in configs:
            groups[config[:2]].append(config)
        results = {mode: load_group(args.result_folder, runs, args.model) for mode, runs in groups.items()
                   if args.model == "all" or any(c[2] == args.model for c in runs)}
        if args.save:
            output = args.result_folder.resolve().parent / "figures"
            output.mkdir(parents=True, exist_ok=True)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if not (args.show or args.save):
        print("Validated inputs. Use --show or --save to plot.")
        return
    if not args.show:
        mpl.use("Agg")
    from matplotlib import pyplot as plt

    figures = []
    with mpl.rc_context(STYLE):
        try:
            for (mode, instruction), data in results.items():
                selected = data.top(args.top)
                runs = groups[mode, instruction]
                model = runs[0][2] if len(runs) == 1 else args.model
                label = f"All {len(runs)} models" if model == "all" else MODEL_NAMES.get(model, model)
                subset = f"{len(data.languages)} languages"
                if len(selected) < len(data.languages):
                    subset = f"Top {len(selected)} of {subset} by distinct ordered H1 points"
                scope = f"{label}   /   {instruction.removeprefix('instruction_').title()}   /   {subset}"
                prefix = f"Summ__{mode}__{instruction}__{args.model}"
                for index, plot in enumerate((profiles, matrix, ranking), 3):
                    fig = plot(plt, data, selected, scope)
                    figures.append(fig)
                    name = f"{prefix}_figure-{index}"
                    fig.canvas.manager.set_window_title(name)
                    if args.save:
                        path = output / (name + ".pdf")
                        fig.savefig(path, bbox_inches="tight", pad_inches=.08)
                        print(f"Saved {path}")
            if args.show:
                plt.show()
        finally:
            for fig in figures:
                plt.close(fig)


if __name__ == "__main__":
    main()
