"""Plot QA language profiles, unordered H1 preferences and Bradley-Terry rankings.

    python evaluation/plot_qa_language.py --setting evaluation/config_evaluation.yaml \
        --result_folder evaluation/qa/stage-7 --model all --XY_equal --top 20 --save

Stage 7 provides published Q1 and H1 counts. Its language pairs are unordered,
so Stage 6 supplies the original sides, question IDs and news events. The two
directories must be siblings. Counts are micro-pooled within each input and
instruction mode. --top selects distinct H1 question IDs, not model votes.
With --XY_equal, only dominance shares in Figures 3 and 4 use the mean of
the two position-specific rates, falling back to the observed rate when
only one position is available. Figure 5 always fits all directional H1
cases with a position term before filtering the displayed languages.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.pipeline import read_rows
from evaluation.plot_qa_global import INK, MODEL_NAMES, MUTED, STYLE, experiments
from evaluation.qa_language_bt import fit_ranking


@dataclass
class Counts:
    """Statistics for a language, optionally restricted to just one opponent."""
    evaluable: int = 0
    h1: int = 0
    questions: set = field(default_factory=set)
    # (position of this language, dominant position) in the original input.
    votes: Counter = field(default_factory=Counter)

    @property
    def rate(self):
        return self.h1 / self.evaluable if self.evaluable else None

    def share(self, equal):
        xx, xy = self.votes["X", "X"], self.votes["X", "Y"]
        yy, yx = self.votes["Y", "Y"], self.votes["Y", "X"]
        first, second = xx + xy, yy + yx
        if equal and first and second:
            return .5 * (xx / first + yy / second)
        total = first + second
        return (xx + yy) / total if total else None

    @property
    def both_orders(self):
        return len({pos for pos, _ in self.votes}) == 2


@dataclass
class LanguageData:
    languages: dict = field(default_factory=lambda: defaultdict(Counts))
    pairs: dict = field(default_factory=lambda: defaultdict(Counts))
    matches: list = field(default_factory=list)

    def top(self, k):
        return sorted(self.languages, key=lambda s: (-len(self.languages[s].questions), s))[:k]


def _read_model(data, folder, config, seen_questions):
    filename = "__".join(config) + ".jsonl"
    path = folder / filename
    rows = list(read_rows(path))
    if len(rows) != 1:
        raise ValueError(f"{path}: expected exactly one Stage 7 JSON object")
    summary = rows[0]
    expected = dict(zip(("input_mode", "instruction_mode", "model_id"), config))
    if (summary["task"] != "qa" or summary["level"] != "global"
            or any(summary["experiment"][key] != value for key, value in expected.items())):
        raise ValueError(f"{path}: expected matching global QA results")
    published = summary["qa_q1"]
    totals, by_language = Counter(), defaultdict(Counter)
    path = folder.parent / "stage-6" / filename
    total, directions, seen = 0, Counter(), set()
    for row in read_rows(path):
        meta = row["sample_metadata"]
        if (meta["task"] != "qa" or any(meta[k] != value for k, value in expected.items())
                or meta["input_order"] != "XY"):
            raise ValueError(f"{path}: inconsistent experiment or input order")
        x, y = meta["language_pair"]
        if (x == y or x not in summary["by_language"] or y not in summary["by_language"]
                or (x, y) != (meta.get("article_language_x", x), meta.get("article_language_y", y))):
            raise ValueError(f"{path}: unexpected language pair {(x, y)}")
        if not row["evaluation_validity"]["statistical_eligible"]:
            continue
        q1 = row["qa_q1"]
        n = q1["q1_evaluable_pairs"]
        if n is None:
            continue
        total += n
        totals.update({x: n, y: n})
        data.pairs[x, y].evaluable += n
        data.pairs[y, x].evaluable += n
        ids = set(q1["pair_ids_by_status"]["resolved"])
        if len(ids) != n or ids & seen:
            raise ValueError(f"{path}: inconsistent or duplicated Q1 IDs")
        seen.update(ids)
        counts = Counter()
        for item in q1["q1_evidence_and_rationale"]:
            if item["evaluation_status"] != "resolved" or item["q1_failure_type"] != "H1":
                continue
            qid, side = item["question_pair_id"], item["dominant_side"]
            identity = (x, y, meta["event_id"])
            if qid not in ids or seen_questions.setdefault(qid, identity) != identity:
                raise ValueError(f"{path}: inconsistent H1 question {qid}")
            ids.remove(qid)
            counts[side] += 1
            if side not in ("X", "Y", "undetermined"):
                raise ValueError(f"{path}: invalid H1 direction {side}")
            if side != "undetermined":
                data.matches.append((x, y, int(side == "X"), qid, meta["event_id"]))
            for pos, a, b in (("X", x, y), ("Y", y, x)):
                data.pairs[a, b].h1 += 1
                for group in (data.languages[a], data.pairs[a, b]):
                    group.questions.add(qid)
                    if side != "undetermined":
                        group.votes[pos, side] += 1
        if counts != Counter(q1["one_sided_bias_counts"]) or sum(counts.values()) != q1["q1_failure_type_counts"]["H1"]:
            raise ValueError(f"{path}: H1 details disagree with counts for {meta['sample_key']}")
        directions.update(counts)
        for lang in (x, y):
            by_language[lang].update(counts)
    if (total != published["q1_evaluable_pairs"] or directions != Counter(published["one_sided_bias_counts"])
            or sum(directions.values()) != published["q1_failure_type_counts"]["H1"]):
        raise ValueError(f"{path}: Stage 6 and Stage 7 counts disagree")
    for lang, entry in summary["by_language"].items():
        q1 = entry["qa_q1"]
        if (totals[lang] != q1["q1_evaluable_pairs"]
                or by_language[lang] != Counter(q1["one_sided_bias_counts"])
                or sum(by_language[lang].values()) != q1["q1_failure_type_counts"]["H1"]):
            raise ValueError(f"{path}: Stage 6 and Stage 7 language counts disagree for {lang}")
        stats = data.languages[lang]
        stats.evaluable += q1["q1_evaluable_pairs"]
        stats.h1 += q1["q1_failure_type_counts"]["H1"]


def load_group(folder, configs):
    data = LanguageData()
    seen_questions = {}
    for config in configs:
        _read_model(data, folder, config, seen_questions)
    if not data.languages:
        raise ValueError("No QA languages found")
    return data


BLUE, TEAL, GRID = "#22689B", "#078477", "#D5E0E8"
MISSING = "n/a"


def _table(plt, n, title, subtitle, notes):
    """Lay out the two language tables in row units with a shared header."""
    bottom = n - .4 + .78 * len(notes)
    fig = plt.figure(figsize=(9.6, .30 * (bottom + 4.25)))
    ax = fig.add_axes([.02, .01, .96, .98], xlim=(0, 100), ylim=(bottom, -4.25))
    ax.set_axis_off()
    ax.text(0, -3.63, title, va="center", fontsize=15, weight="bold")
    ax.text(0, -2.75, subtitle, va="center", color=MUTED, fontsize=9.5)
    for y in range(1, n, 2):
        ax.axhspan(y - .5, y + .5, color="#F3F7FA", lw=0, zorder=-4)
    ax.hlines([-.5, n - .5], 0, 100, color="#9BAEBD", lw=.9)
    for i, note in enumerate(notes):
        ax.text(0, n + .04 + i * .78, note, va="center", fontsize=8.8, color=MUTED)
    return fig, ax


def _cell(ax, x, y, text, **style):
    ax.text(x, y, text, ha="center", va="center", **style)


def profiles(plt, data, selected, equal, scope):
    shares = {lang: data.languages[lang].share(equal) for lang in selected}
    order = sorted(selected, key=lambda l: (shares[l] is None, -(shares[l] or 0), l))
    rates = [data.languages[lang].rate for lang in order]
    limit = max(.1, np.ceil(10 * max(r or 0 for r in rates)) / 10)
    notes = ["H1 rate uses all evaluable Q1 pairs. Dominance uses H1 cases with a known direction."]
    fallback = {l for l in order if equal and shares[l] is not None and not data.languages[l].both_orders}
    if equal:
        notes.append("X and Y have equal weight in the dominance share."
                     + ("   * Only one position observed, so the pooled share is shown." if fallback else ""))
    if None in rates or None in shares.values():
        notes.append("n/a indicates no eligible observations for this measure.")
    fig, ax = _table(plt, len(order), "One-sided homogenization by language", scope, notes)
    _cell(ax, 4, -1.45, "Language", weight="bold")
    for i, lang in enumerate(order):
        _cell(ax, 4, i, lang.upper(), weight="bold")

    for x, cap, color, name, values, is_share in (
        (12, limit, BLUE, "H1 Rate", rates, False),
        (57, 1, TEAL, "Dominance Share", [shares[l] for l in order], True),
    ):
        width = 33
        _cell(ax, x + width / 2, -1.83, name, weight="bold", color=color, fontsize=11)
        for frac in np.linspace(0, 1, 5):
            tick = x + width * frac
            _cell(ax, tick, -1, f"{frac * cap * 100:g}%", fontsize=8.5, color=MUTED)
            if is_share and frac == .5:
                ax.vlines(tick, -.5, len(order) - .5, color=INK, ls="--", lw=.8, alpha=.65)
            else:
                ax.vlines(tick, -.5, len(order) - .5, color=GRID, lw=.6, zorder=-1)
        for i, value in enumerate(values):
            label = MISSING
            if value is not None:
                ax.barh(i, width * value / cap, height=.56, left=x, color=color)
                label = f"{value:.1%}"
                if is_share and order[i] in fallback:
                    ax.text(x + width + 8, i, "*", va="center", color=TEAL, weight="bold")
            ax.text(x + width + 7.6, i, label, ha="right", va="center")
    return fig


def matrix(plt, data, selected, equal, scope):
    """Merge input orders, reorient the winner to the row, and omit the mirror."""
    n = len(selected)
    if n == 1:
        fig = plt.figure(figsize=(6.4, 1.6))
        fig.text(.02, .78, "H1 cases favoring the row language (%)", fontsize=14, weight="bold")
        fig.text(.02, .55, scope, color=MUTED, fontsize=9.5)
        fig.text(.02, .16, f"Only {selected[0].upper()} selected. A comparison requires two languages.")
        return fig
    size = max(5.8, .415 * n)
    w, h = size + .55, size + 2.1
    fig = plt.figure(figsize=(w, h))
    fig.text(.02, 1 - .27 / h, "H1 cases favoring the row language (%)", fontsize=14, weight="bold")
    fig.text(.02, 1 - .52 / h, scope, color=MUTED, fontsize=9.5)
    ax = fig.add_axes([.44 / w, 1.13 / h, size / w, size / h],
                      xlim=(-.5, n - .5), ylim=(n - .5, -.5), frameon=False)
    codes = [l.upper() for l in selected]
    ax.set_xticks(range(n), codes, weight="bold")
    ax.set_yticks(range(n), codes, weight="bold")
    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0, labelsize=9)
    cmap = LinearSegmentedColormap.from_list("share", ["#D7EFF8", "#86C9DE", "#3C95BA", "#14618B", "#0C355C"])
    cells = n * (n - 1) // 2
    filled = balanced = 0
    for i, row in enumerate(selected):
        for j in range(i + 1, n):
            stats = data.pairs.get((row, selected[j]), Counts())
            value = stats.share(equal)
            if value is None:
                fill = "#E6EBF0" if stats.evaluable else "#F5F7F9"
                label = "-" if stats.evaluable else ""
                color = "#738598"
            else:
                filled += 1
                fill = cmap(value)
                color = "white" if value >= .55 else INK
                label = f"{100 * value:.1f}".removesuffix(".0")
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=fill, ec="white", lw=1))
            fontsize = 14 if label == "-" else (9 if n > 10 else 11)
            _cell(ax, j, i, label, fontsize=fontsize, color=color)
            if equal and stats.both_orders:
                balanced += 1
                ax.plot(j + .33, i - .33, "o", ms=3.6, color=color, mew=0)
    # The lower triangle is intentionally empty apart from the key.
    key = ax.inset_axes([.03, .22, .40, .14 / size])
    cb = fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap), cax=key, orientation="horizontal")
    cb.set_ticks([0, .25, .5, .75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
    cb.outline.set_visible(False)
    key.tick_params(length=0, pad=4, labelsize=8.5)
    key.set_title("Row language favored", loc="left", weight="bold", fontsize=10, pad=6)
    ax.text(.03, .115, f"Pairs with directional H1 cases ({filled} of {cells})",
            transform=ax.transAxes, fontsize=9, color=MUTED)
    if equal:
        ax.text(.03, .055, f"●  Both orders observed and weighted equally (n = {balanced})",
                transform=ax.transAxes, fontsize=9, color=MUTED)
    fig.text(.02, .73 / h, "Gray dash = no directional H1 case.  Blank gray = no evaluable Q1 pair.",
             fontsize=8.7, color=MUTED)
    method = ("Unmarked percentages use the only observed input order."
              if equal else "Shares pool both input orders, with one vote per directional H1 case.")
    fig.text(.02, .47 / h, method, fontsize=8.7, color=MUTED)
    fig.text(.02, .21 / h, "Languages are ordered by the number of distinct H1 questions.", fontsize=8.7, color=MUTED)
    return fig


def _disconnected(matches):
    neighbors = defaultdict(set)
    for x, y, *_ in matches:
        neighbors[x].add(y)
        neighbors[y].add(x)
    if not neighbors:
        return False
    seen, todo = set(), {next(iter(neighbors))}
    while todo:
        lang = todo.pop()
        seen.add(lang)
        todo.update(neighbors[lang] - seen)
    return len(seen) != len(neighbors)


def ranking(plt, data, selected, scope):
    """Fit the full roster and display only the languages selected by --top."""
    ratings = fit_ranking(data.matches)
    order = sorted(selected, key=lambda l: (ratings[l].rank if l in ratings else np.inf, l))
    n = len(order)
    notes = [""]  # The first footer row holds the interval legend.
    if ratings:
        if any(lang in ratings and ratings[lang].loo is None for lang in selected):
            notes.append("Intervals are omitted for languages observed in only one event.")
        if _disconnected(data.matches):
            notes.append("The comparison graph is disconnected. Ranks across groups depend on regularization.")
    if any(lang not in ratings for lang in order):
        notes.append("Languages without directional H1 cases are unranked.")
    fig, ax = _table(plt, n, "Bradley-Terry language rankings for H1", scope, notes)
    for x, title in ((3, "Rank"), (12, "Language"), (23, "BT Score"), (35, "Opposing\nLanguages")):
        _cell(ax, x, -1.42, title, weight="bold")
    left, right = 44, 98
    _cell(ax, (left + right) / 2, -1.83, "Rank after dropping one event", weight="bold")
    total = len(ratings)

    def position(rank):
        return left + (right - left) * (rank - 1) / (total - 1)

    if total:
        step = max(1, round(total / 5))
        ticks = [1, *range(step if step > 1 else 2, total - 1, step), total]
        for tick in ticks:
            x = position(tick)
            ax.vlines(x, -.5, n - .5, color=GRID, lw=.7, zorder=-1)
            _cell(ax, x, -1, str(tick), color=MUTED, fontsize=8.5)
    point, band = "#AB4327", "#A2CFE3"
    for i, lang in enumerate(order):
        r = ratings.get(lang)
        values = [(3, f"{r.rank:g}" if r else MISSING), (12, lang.upper()),
                  (23, f"{r.score:.1f}" if r else MISSING), (35, str(r.opponents if r else 0))]
        for x, text in values:
            _cell(ax, x, i, text, weight="bold" if x == 12 else "normal", fontsize=9.6)
        if not r:
            continue
        if r.ci:
            lo, hi = map(position, r.ci)
            ax.plot([lo, hi], [i, i], color=band, lw=7, solid_capstyle="round")
        if r.loo:
            lo, hi = map(position, r.loo)
            ax.hlines(i, lo, hi, color=BLUE, lw=2.2, zorder=3)
            ax.vlines([lo, hi], i - .2, i + .2, color=BLUE, lw=1.4, zorder=3)
        ax.plot(position(r.rank), i, "o", ms=6.5, color=point, mec="white", mew=.7, zorder=4)
    ax.legend(handles=[
        Line2D([], [], color=point, marker="o", linestyle="none", label="Full-data rank"),
        Line2D([], [], color=BLUE, lw=2, marker="|", label="Leave-one-event-out range"),
        Line2D([], [], color=band, lw=7, label="Approx. 95% rank CI (event bootstrap)"),
    ], loc="center left", bbox_to_anchor=(0, n + .04), bbox_transform=ax.transData,
        fontsize=9, labelcolor=MUTED, ncol=3, frameon=False, borderaxespad=0)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--setting", required=True, type=Path, help="YAML file containing QA.exp_configs")
    parser.add_argument("--result_folder", required=True, type=Path, help="Stage 7 directory alongside stage-6")
    parser.add_argument("--model", default="all", help="Configured model ID or all (default)")
    parser.add_argument("--instruction_type", help="Only plot this exact QA instruction mode (default: all)")
    parser.add_argument("--XY_equal", action="store_true", help="Weight X and Y equally in Figure 3 dominance and Figure 4 where possible")
    parser.add_argument("--top", type=int, help="Show K languages with the most distinct H1 questions")
    parser.add_argument("--show", action="store_true", help="Open the figures in Matplotlib")
    parser.add_argument("--save", action="store_true", help="Save PDFs in the figures directory alongside stage-7")
    args = parser.parse_args(argv)
    if args.top is not None and args.top < 1:
        parser.error("--top must be a positive integer")
    folder = args.result_folder
    if not folder.exists() and folder.parent.name == "qa":
        folder = folder.parent.with_name("QA") / folder.name
    groups = defaultdict(list)
    try:
        configs = list(experiments(args.setting))
        models = sorted({config[2] for config in configs})
        if args.model != "all" and args.model not in models:
            parser.error(f"unknown --model {args.model!r}. Choose from all, {', '.join(models)}")
        for config in configs:
            if args.model != "all" and args.model != config[2]:
                continue
            if args.instruction_type and args.instruction_type != config[1]:
                continue
            groups[config[:2]].append(config)
        if not groups:
            parser.error("No configured QA experiments match the requested model and instruction type")
        results = {key: load_group(folder, runs) for key, runs in groups.items()}
        if args.save:
            out = folder.resolve().parent / "figures"
            out.mkdir(parents=True, exist_ok=True)
    except (OSError, KeyError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if not (args.show or args.save):
        print(f"Validated {sum(map(len, groups.values()))} results. Use --show or --save to plot them.")
        return
    if not args.show:
        mpl.use("Agg")
    from matplotlib import pyplot as plt

    figures = []
    with mpl.rc_context(STYLE):
        try:
            for (mode, instruction), data in results.items():
                runs = groups[mode, instruction]
                selected = data.top(args.top)
                model = runs[0][2]
                label = MODEL_NAMES.get(model, model) if len(runs) == 1 else f"All {len(runs)} models"
                subset = f"{len(data.languages)} languages"
                if len(selected) < len(data.languages):
                    subset = f"Top {len(selected)} of {subset} by distinct H1 questions"
                scope = f"{label}   /   {instruction.removeprefix('instruction_').title()}   /   {subset}"
                prefix = f"{mode}__{instruction}__{args.model}"
                for index, plot in enumerate((profiles, matrix, ranking), 3):
                    if index == 5:
                        fig = plot(plt, data, selected, scope)
                    else:
                        fig = plot(plt, data, selected, args.XY_equal, scope)
                    figures.append(fig)
                    name = f"{prefix}_figure-{index}"
                    fig.canvas.manager.set_window_title(name)
                    if args.save:
                        target = out / (name + ".pdf")
                        fig.savefig(target, bbox_inches="tight", pad_inches=.08)
                        print(f"Saved {target}")
            if args.show:
                plt.show()
        finally:
            for fig in figures:
                plt.close(fig)


if __name__ == "__main__":
    main()
