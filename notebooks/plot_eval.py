import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns

    ROOT = mo.notebook_dir().parent
    sys.path.insert(0, str(ROOT))
    import utils
    from scripts import plot_eval as pe
    from scripts import plot_pairwise_vs_differences as pvd

    return ROOT, mo, np, pd, pe, plt, pvd, sns, utils


@app.cell
def _(mo):
    mo.md(r"""
    # eval results across models

    Plots every model scored by `scripts/eval.py` (and `eval_slor_manual.py`) in `eval_output/`.
    Pick the benchmark version below. Each model's results on its baby version (CHILDES
    formatting, rare words dropped) are drawn as triangles beside its circle, matched by
    assertion; dark mean dots and the hardest-assertion ranking use the regular results only.
    Results scored on an older pairs file are skipped with a warning (re-run `eval.py`). Figures go
    to `figures/`, prefixed like `plot_eval.py`'s (`pairwise_` for the pairwise version).
    """)
    return


@app.cell
def _(mo):
    version = mo.ui.dropdown(
        {"differences": ("pairs.csv", "baby_pairs.csv"), "pairwise": ("pairs_pairwise.csv", "baby_pairs_pairwise.csv")},
        value="differences", label="benchmark version",
    )
    condition = mo.ui.dropdown(
        ["critical", "control", "all"], value="critical", label="hardest-assertions condition"
    )
    top_n = mo.ui.slider(5, 30, value=10, label="hardest assertions shown")
    mo.hstack([version, condition, top_n], justify="start")
    return condition, top_n, version


@app.cell
def _(ROOT, pe, sns, version):
    EVAL_DIR = ROOT / "eval_output"
    PAIRS, BABY = (ROOT / "benchmark" / "data" / f for f in version.value)
    FIGURES = ROOT / "figures"
    TAG = pe.output_prefix(str(PAIRS), False)
    all_results = pe.add_group_labels(pe.load_results(str(EVAL_DIR), str(PAIRS), str(BABY)), str(PAIRS))
    labels = pe.assertion_labels(str(PAIRS))
    models = sorted(all_results["model"].unique())
    palette = dict(zip(models, pe.MODEL_COLORS))
    sns.set_theme(style="whitegrid", rc={"axes.edgecolor": pe.MUTED, "grid.color": "#e4e3df"})
    return EVAL_DIR, FIGURES, PAIRS, TAG, all_results, labels, models, palette


@app.cell
def _(all_results):
    all_results.groupby(["model", "source", "condition_type"])["correct"].mean().unstack()
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Topline: syntax vs. semantics/pragmatics

    Critical-assertion accuracy per model, split by each condition's `category` in
    `config.json`: `syntax` (CP + Q, NP complement, factive island, ellipsis), `sem/prag`
    (entailment, projection, at-issueness) and `both` (slifting). Each assertion counts once,
    so a category's accuracy is weighted by how many assertions each of its phenomena has.
    `phenomenon mean` instead averages its phenomena's accuracies, weighting each equally.
    """)
    return


@app.cell
def _(PAIRS, all_results, pd):
    _category = (
        pd.read_csv(PAIRS, keep_default_na=False, na_values=[])
        .drop_duplicates("assertion_id").set_index("assertion_id")["category"]
    )
    _critical = all_results[all_results["condition_type"] == "critical"].assign(
        category=lambda d: d["assertion_id"].map(_category)
    )
    _by_assertion = _critical.groupby(["model", "source", "category"])["correct"].agg(accuracy="mean", n="count")
    _by_phenomenon = (
        _critical.groupby(["model", "source", "category", "phenomenon"])["correct"].mean()
        .groupby(["model", "source", "category"]).mean().rename("phenomenon mean")
    )
    topline = _by_assertion.join(_by_phenomenon).round(3).reset_index()
    topline = topline.pivot_table(
        index=["model", "source"], columns="category", values=["accuracy", "phenomenon mean", "n"]
    ).swaplevel(axis=1).sort_index(axis=1, level=0)
    topline
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Accuracy by phenomenon and group

    Critical assertions on the left, control on the right, sharing the y axis. Each dark dot is
    the mean across models with a 95% bootstrap CI over assertions; lighter dots are single models.
    Phenomena are ordered by mean critical accuracy; groups (`group_id` from `pairs.csv`) by id.
    """)
    return


@app.cell
def _(models, palette, pe, plt):
    def accuracy_by_condition(results, by, figsize, order):
        """pe.plot_accuracy_by_condition, returning the figure instead of saving it."""
        _control = results[results["condition_type"] == "control"]
        _control_order = [k for k in order if k in set(_control[by])]
        _fig, _axes = plt.subplots(
            1, 2, figsize=figsize, sharey=True,
            gridspec_kw={"width_ratios": [len(order), max(len(_control_order), 1)]},
        )
        for _ax, _condition, _panel_order in zip(_axes, ["critical", "control"], [order, _control_order]):
            pe.draw_accuracy(_ax, results[results["condition_type"] == _condition], models, palette, by, _panel_order)
            _ax.set_title(f"{_condition} assertions", loc="left", color=pe.INK)
        _axes[1].set_ylabel("")
        pe.add_legend(_axes[1], models, palette, "mean across models (95% CI)",
                      overlay_label=pe.overlay_label(results), loc="upper left", bbox_to_anchor=(1.02, 1.0))
        _fig.tight_layout()
        return _fig

    return (accuracy_by_condition,)


@app.cell
def _(FIGURES, TAG, accuracy_by_condition, all_results, utils):
    # order phenomena by mean critical accuracy, shared by the critical and control panels
    _critical = all_results[(all_results["condition_type"] == "critical") & ~all_results["overlay"]]
    _order = (
        _critical.groupby(["phenomenon", "assertion_id"])["correct"].mean()
        .groupby("phenomenon").mean().sort_values(ascending=False).index
    )
    _fig = accuracy_by_condition(all_results, "phenomenon", (15, 5.5), _order)
    utils.save_figure(_fig, str(FIGURES / f"{TAG}plot_accuracy_by_phenomenon.png"))
    return


@app.cell
def _(FIGURES, TAG, accuracy_by_condition, all_results, utils):
    _order = all_results.sort_values("group")["group"].unique()
    _fig = accuracy_by_condition(all_results, "group", (24, 6.5), _order)
    utils.save_figure(_fig, str(FIGURES / f"{TAG}plot_accuracy_by_group.png"))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Split-half reliability by phenomenon

    How consistently a phenomenon's critical assertions rank the models
    (`pe.split_half_reliability`). The assertions are split into two random halves, every model is
    scored on each half, and the two scores are correlated across models (Pearson), stepped up to
    full length with Spearman-Brown, $2r/(1+r)$. The dot is the median over 2,000 random splits,
    and the bar spans the middle 95%. That bar is the spread over splits, not a confidence interval.
    It's done for accuracy and for mean margin, separately for the regular pairs (circles) and the
    baby version (triangles).

    Read these with two caveats.
    - **Only the models in `eval_output/` scored on the current pairs file count** (5 now; stale ones
      are skipped). With 5 models one correlation is noisy, which is why the bars are wide.
      Phenomena where the models barely differ (near ceiling) come out low or unstable even when
      their items are fine.
    - **Halves are split by assertion, so surface variants of one sentence frame (names, tense) land
      in both halves.** That makes these an upper bound on reliability across new frames.
      Parenthetical has a single frame and Factive island five.
    """)
    return


@app.cell
def _(FIGURES, TAG, all_results, mo, np, pd, pe, plt, utils):
    _critical = all_results[all_results["condition_type"] == "critical"]
    reliability = pd.concat(
        [pe.split_half_reliability(_critical, "phenomenon", _value) for _value in ("correct", "margin")], ignore_index=True
    )
    _order = (
        _critical[~_critical["overlay"]].groupby(["phenomenon", "assertion_id"])["correct"].mean()
        .groupby("phenomenon").mean().sort_values(ascending=False).index.tolist()
    )
    _sources = sorted(reliability["source"].unique(), key=lambda s: s.startswith("baby"))
    _style = {s: ("o", pe.INK) if not s.startswith("baby") else ("^", pe.MODEL_COLORS[1]) for s in _sources}
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(_order) + 1.8), sharey=True)
    for _ax, (_value, _title) in zip(_axes, [("correct", "accuracy"), ("margin", "mean margin")]):
        for _k, _source in enumerate(_sources):
            _d = reliability[(reliability["value"] == _value) & (reliability["source"] == _source)].set_index("phenomenon").reindex(_order)
            _y = np.arange(len(_order)) + (_k - (len(_sources) - 1) / 2) * 0.22
            _marker, _color = _style[_source]
            _ax.hlines(_y, _d["lo"].clip(lower=-0.5), _d["hi"], color=_color, linewidth=1.6, alpha=0.6)
            _ax.scatter(_d["reliability"], _y, marker=_marker, s=45, color=_color, edgecolor="white", linewidth=1, zorder=3, label=_source)
        for _line in (0.7, 0.9):
            _ax.axvline(_line, color=pe.MUTED, linewidth=0.8, linestyle=":", alpha=0.7)
        _ax.set_xlim(-0.5, 1.02)
        _ax.set_yticks(np.arange(len(_order)), _order)
        _ax.invert_yaxis()
        _ax.set_xlabel("split-half reliability (Spearman-Brown)", color=pe.MUTED)
        _ax.set_title(f"{_title} (critical)", loc="left", color=pe.INK)
        pe.style_axes(_ax)
    _axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _fig.tight_layout()
    utils.save_figure(_fig, str(FIGURES / f"{TAG}plot_split_half_reliability.png"))
    reliability.to_csv(FIGURES / f"{TAG}plot_split_half_reliability.csv", index=False)
    mo.vstack([_fig, reliability.round(3)])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### One split, half A vs. half B

    What a single split looks like: each phenomenon's critical assertions are split into two random
    halves (separately per pairs file), and every model gets one point at (score on half A, score
    on half B). Circles are the regular pairs, triangles the baby version. The dotted line is
    $y = x$. Reliability is high when the models spread out along the diagonal, and low when
    they bunch together so that sampling noise (scatter off the diagonal) is as large as the gaps
    between them. Each panel lists the Pearson $r$ between halves and its Spearman-Brown value per
    pairs file. Change the seed to draw another split.
    """)
    return


@app.cell
def _(mo):
    split_seed = mo.ui.number(start=0, stop=10_000, value=0, label="split seed")
    split_seed
    return (split_seed,)


@app.cell
def _(
    FIGURES,
    TAG,
    all_results,
    models,
    np,
    palette,
    pe,
    plt,
    split_seed,
    utils,
):
    _critical = all_results[all_results["condition_type"] == "critical"]
    _order = (
        _critical[~_critical["overlay"]].groupby(["phenomenon", "assertion_id"])["correct"].mean()
        .groupby("phenomenon").mean().sort_values(ascending=False).index.tolist()
    )
    _sources = sorted(_critical["source"].unique(), key=lambda s: s.startswith("baby"))
    _markers = {s: "^" if s.startswith("baby") else "o" for s in _sources}
    _rng = np.random.default_rng(split_seed.value)

    def _halves(d, value):
        """Per-model mean `value` on two random halves of the assertions (one split)."""
        x = d.pivot_table(index="model", columns="assertion_id", values=value, aggfunc="mean")
        in_a = np.zeros(x.shape[1], bool)
        in_a[_rng.permutation(x.shape[1])[: x.shape[1] // 2]] = True
        return x.loc[:, in_a].mean(axis=1), x.loc[:, ~in_a].mean(axis=1)

    _values = [("correct", "accuracy"), ("margin", "mean margin")]
    _ncols = len(_order)
    _fig, _axes = plt.subplots(len(_values), _ncols, figsize=(2.6 * _ncols, 2.9 * len(_values)), squeeze=False)
    for _row, (_value, _title) in enumerate(_values):
        for _col, _phen in enumerate(_order):
            _ax = _axes[_row, _col]
            _lines, _all = [], []
            for _source in _sources:
                _d = _critical[(_critical["phenomenon"] == _phen) & (_critical["source"] == _source)]
                if _d["assertion_id"].nunique() < 2:
                    continue
                _a, _b = _halves(_d, _value)
                for _model in _a.index:
                    _ax.scatter(_a[_model], _b[_model], marker=_markers[_source], s=40, color=palette.get(_model, pe.MUTED),
                                edgecolor="white", linewidth=0.8, zorder=3)
                _all += [*_a, *_b]
                _r = np.corrcoef(_a, _b)[0, 1] if _a.std() > 0 and _b.std() > 0 else np.nan
                _lines.append(f"{'baby' if _source.startswith('baby') else 'reg'}: r={_r:.2f}, SB={2 * _r / (1 + _r):.2f}")
            if _all:
                _lo, _hi = min(_all), max(_all)
                _pad = max((_hi - _lo) * 0.15, 0.01)
                _lim = (_lo - _pad, _hi + _pad)
                _ax.plot(_lim, _lim, color=pe.MUTED, linestyle=":", linewidth=0.9, zorder=1)
                _ax.set_xlim(_lim)
                _ax.set_ylim(_lim)
                _ax.set_aspect("equal")
            _ax.text(0.03, 0.97, "\n".join(_lines), transform=_ax.transAxes, va="top", fontsize=7, color=pe.INK)
            _ax.tick_params(labelsize=7)
            if _row == 0:
                _ax.set_title(_phen, fontsize=10, color=pe.INK)
            if _col == 0:
                _ax.set_ylabel(f"{_title}\nhalf B", color=pe.MUTED)
            _ax.set_xlabel("half A", color=pe.MUTED, fontsize=8)
            pe.style_axes(_ax)
    _handles = [plt.Line2D([], [], marker="o", linestyle="none", color=palette[m], label=m) for m in models]
    _handles += [plt.Line2D([], [], marker=_markers[s], linestyle="none", color=pe.MUTED, label=s) for s in _sources]
    _fig.legend(handles=_handles, frameon=False, loc="lower center", ncol=len(_handles), bbox_to_anchor=(0.5, -0.04))
    _fig.suptitle(f"Split-half scores per model, one random split (seed {split_seed.value}), critical assertions",
                  color=pe.INK, x=0.01, ha="left")
    _fig.tight_layout()
    utils.save_figure(_fig, str(FIGURES / f"{TAG}plot_split_half_scatter.png"))
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Within-model split-half reliability

    The main reliability question: **for one model, does a phenomenon give consistent answers?**
    Each phenomenon is broken into **cells**, by default one sentence frame (`seed_id`) × one contrast
    (`comparison_type`), and each cell holds the frame's surface variants (subject, tense, …). For
    one model, every cell's assertions are split into two random halves (stratified, so each cell is
    halved), and the cells' half-A scores are correlated with their half-B scores (Pearson across
    cells), then stepped up with Spearman-Brown, $2r/(1+r)$ (`pe.within_model_reliability`). The dot is
    the median over 2,000 splits and the bar spans the middle 95%. High means the same cells come
    out easy or hard for that model on any half of the items.

    Caveats:
    - It needs at least 3 cells. With frame × contrast, CP + Q, Factive island and Parenthetical have
      only 2 and get no value. The finer cell option below (adding tense × negation) gives CP + Q 8
      and Factive island 4, but Parenthetical stays at 2.
    - Cells all at ceiling leave nothing to correlate, so accuracy can come out low or undefined while
      margin, which is continuous, stays high. `undefined_share` in the table counts those splits.
    - The value depends on how many cells there are and how different they truly are, so compare it
      within a phenomenon (across models, regular vs. baby), not across phenomena.
    """)
    return


@app.cell
def _(mo):
    cell_def = mo.ui.dropdown(
        {"frame × contrast": ("seed_id", "comparison_type"),
         "frame × contrast × tense × negation": ("seed_id", "comparison_type", "tense", "negation")},
        value="frame × contrast", label="cell",
    )
    cell_def
    return (cell_def,)


@app.cell
def _(
    FIGURES,
    TAG,
    all_results,
    cell_def,
    mo,
    models,
    np,
    palette,
    pd,
    pe,
    plt,
    utils,
):
    CELLS = list(cell_def.value)
    _critical = all_results[all_results["condition_type"] == "critical"]
    within = pd.concat(
        [pe.within_model_reliability(_critical, CELLS, "phenomenon", _value) for _value in ("correct", "margin")],
        ignore_index=True,
    )
    _order = (
        _critical[~_critical["overlay"]].groupby(["phenomenon", "assertion_id"])["correct"].mean()
        .groupby("phenomenon").mean().sort_values(ascending=False).index.tolist()
    )
    _sources = sorted(within["source"].unique(), key=lambda s: s.startswith("baby"))
    _ncells = within[within["source"] == _sources[0]].groupby("phenomenon")["cells"].max()
    _ticks = [f"{p} ({_ncells.get(p, 0)} cells)" for p in _order]
    _fig, _axes = plt.subplots(len(_sources), 2, figsize=(12, (0.5 * len(_order) + 1.2) * len(_sources)),
                               sharey=True, squeeze=False)
    for _i, _source in enumerate(_sources):
        _marker = "^" if _source.startswith("baby") else "o"
        for _j, (_value, _title) in enumerate([("correct", "accuracy"), ("margin", "mean margin")]):
            _ax = _axes[_i, _j]
            for _k, _model in enumerate(models):
                _d = within[(within["source"] == _source) & (within["value"] == _value) & (within["model"] == _model)]
                _d = _d.set_index("phenomenon").reindex(_order)
                _y = np.arange(len(_order)) + (_k - (len(models) - 1) / 2) * 0.14
                _ax.hlines(_y, _d["lo"].clip(lower=-0.5), _d["hi"], color=palette[_model], linewidth=1.2, alpha=0.45)
                _ax.scatter(_d["reliability"].clip(lower=-0.5), _y, marker=_marker, s=34, color=palette[_model],
                            edgecolor="white", linewidth=0.8, zorder=3, label=_model)
            for _line in (0.7, 0.9):
                _ax.axvline(_line, color=pe.MUTED, linewidth=0.8, linestyle=":", alpha=0.7)
            _ax.set_xlim(-0.52, 1.02)
            _ax.set_yticks(np.arange(len(_order)), _ticks)
            _ax.invert_yaxis() if _j == 0 else None
            _ax.set_title(f"{_title}, {_source}", loc="left", color=pe.INK)
            _ax.set_xlabel("within-model split-half reliability (Spearman-Brown)", color=pe.MUTED)
            pe.style_axes(_ax)
    _axes[0, 1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _fig.suptitle(f"Within-model reliability, cell = {cell_def.selected_key}, critical (values below -0.5 drawn at -0.5)",
                  color=pe.INK, x=0.01, ha="left")
    _fig.tight_layout()
    utils.save_figure(_fig, str(FIGURES / f"{TAG}plot_within_model_reliability.png"))
    within.to_csv(FIGURES / f"{TAG}plot_within_model_reliability.csv", index=False)
    _summary = (
        within.pivot_table(index="phenomenon", columns=["value", "source", "model"], values="reliability")
        .reindex(_order).round(2)
    )
    mo.vstack([_fig, mo.md("Median Spearman-Brown per model (blank = fewer than 3 cells or undefined):"), _summary,
               within.round(3)])
    return CELLS, within


@app.cell
def _(mo):
    mo.md(r"""
    ## Hardest assertions

    The assertions with the lowest mean margin across models (rank 1 diff $-$ rank 2 diff, in
    log-prob per token; above 0 means correct), restricted to the condition picked above, and at
    most two per group. Dark dots carry a 95% bootstrap CI over models. The full ranking (with no
    per-group cap) is written beside the figure as `plot_hardest_assertions.csv`.
    """)
    return


@app.cell
def _(
    FIGURES,
    TAG,
    all_results,
    condition,
    labels,
    models,
    palette,
    pe,
    plt,
    sns,
    top_n,
    utils,
):
    _results = all_results if condition.value == "all" else all_results[all_results["condition_type"] == condition.value]
    _ranking = _results[~_results["overlay"]].groupby("assertion_id")["margin"].mean().sort_values()
    hardest_ranking = _ranking.rename("mean_margin").reset_index()
    hardest_ranking.insert(1, "label", hardest_ranking["assertion_id"].map(labels).str.replace("\n", " "))
    hardest_ranking.to_csv(FIGURES / f"{TAG}plot_hardest_assertions.csv", index=False)

    # at most MAX_PER_GROUP per group, so one hard condition doesn't fill the whole plot
    MAX_PER_GROUP = 2
    _group_of = _results.drop_duplicates("assertion_id").set_index("assertion_id")["group"]
    _hardest = (
        _ranking.to_frame().assign(group=_group_of)
        .groupby("group", sort=False).head(MAX_PER_GROUP)
        .head(top_n.value).index.tolist()
    )
    _data = _results[_results["assertion_id"].isin(_hardest)].assign(label=lambda d: d["assertion_id"].map(labels))
    _order = [labels[a] for a in _hardest]
    _fig, _ax = plt.subplots(figsize=(14, 0.95 * top_n.value + 1.5))
    _ax.axvline(0, color=pe.INK, lw=1)
    pe.draw_models(_ax, _data, models, palette, x="margin", y="label", order=_order, orient="h")
    sns.pointplot(
        data=_data[~_data["overlay"]], x="margin", y="label", order=_order, linestyle="none", color=pe.INK,
        markersize=9, errorbar=("ci", 95), n_boot=pe.N_BOOT, seed=pe.SEED, capsize=0.12,
        err_kws={"linewidth": 1.6}, orient="h", ax=_ax,
    )
    _ax.set_xlim(right=max(_data["margin"].max() + 0.1, 0.15))
    _ax.set_xlabel("margin: rank 1 diff - rank 2 diff (log-prob per token); above 0 = correct")
    _ax.set_ylabel("")
    _ax.grid(axis="y", visible=False)
    _ax.tick_params(axis="y", labelsize=8)
    _ax.set_title(f"{top_n.value} hardest assertions (lowest mean margin)", loc="left", color=pe.INK, pad=34)
    pe.style_axes(_ax)
    _label = pe.overlay_label(_data)
    pe.add_legend(_ax, models, palette, "mean across models (95% CI)", overlay_label=_label,
                  loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(models) + 1 + bool(_label))
    _fig.tight_layout()
    utils.save_figure(_fig, str(FIGURES / f"{TAG}plot_hardest_assertions.png"))
    return (hardest_ranking,)


@app.cell
def _(hardest_ranking):
    hardest_ranking
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Differences vs. pairwise

    Accuracy on `pairs.csv` (differences of differences) against `pairs_pairwise.csv` (plain
    minimal pairs), one panel per model that has both `eval_results-<model>.csv` and
    `pairwise_eval_results-<model>.csv`: a row per phenomenon (critical), then overall critical
    and overall control, with the two accuracies joined by a line.
    """)
    return


@app.cell
def _(EVAL_DIR, FIGURES, pd, pe, plt, pvd, utils):
    _runs = pvd.load_runs(str(EVAL_DIR))
    _fig, _axes = plt.subplots(1, len(_runs), figsize=(3.2 * len(_runs) + 1.5, 4.2), sharey=True, sharex=True)
    _axes = [_axes] if len(_runs) == 1 else _axes
    for _ax, (_label, _differences, _pairwise) in zip(_axes, _runs):
        _table = pd.DataFrame({"differences": pvd.accuracy_rows(_differences), "pairwise": pvd.accuracy_rows(_pairwise)})
        _order = [r for r in _table.index if not r.startswith("Overall")] + ["Overall (critical)", "Overall (control)"]
        _table = _table.loc[_order[::-1]]
        _y = range(len(_table))
        _ax.hlines(_y, _table.min(axis=1), _table.max(axis=1), color=pe.MUTED, linewidth=1.5, alpha=0.5, zorder=1)
        for _version, _color in pvd.VERSION_COLORS.items():
            _ax.scatter(_table[_version], _y, s=50, color=_color, edgecolor="white", linewidth=1.5, zorder=2, label=_version)
        _ax.axhline(1.5, color=pe.MUTED, linewidth=0.8, alpha=0.4)
        _ax.set_yticks(list(_y), _table.index)
        _ax.set_title(_label, fontsize=10, color=pe.INK)
        _ax.set_xlim(0.5, 1.02)
        _ax.set_xticks([0.6, 0.8, 1.0])
        _ax.set_xlabel("accuracy", color=pe.MUTED)
        pe.style_axes(_ax)
    _axes[-1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _fig.suptitle("Accuracy: differences of differences vs pairwise minimal pairs", color=pe.INK)
    _fig.tight_layout()
    utils.save_figure(_fig, str(FIGURES / "plot_pairwise_vs_differences.png"))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## One model across many splits

    The within-model reliability above, drawn for one model (default: the Llama with the best
    critical accuracy on the regular pairs). Each faint mark is one cell on one random split, at
    (score on half A, score on half B), and the same cell is redrawn for every split shown, so each
    cell appears as a small cloud. Clouds that are tight and spread along the dotted $y = x$ line mean
    high reliability. Clouds that overlap or stretch across the line mean low. Each panel shows the
    median Spearman-Brown over 2,000 splits (from the table above) and the mean $r$ over the splits
    drawn. Cells follow the cell option chosen above.
    """)
    return


@app.cell
def _(all_results, mo):
    _critical = all_results[(all_results["condition_type"] == "critical") & ~all_results["overlay"]]
    _llamas = _critical[_critical["model"].str.startswith("llama")].groupby("model")["correct"].mean().sort_values(ascending=False)
    single_model = mo.ui.dropdown(sorted(all_results["model"].unique()), value=_llamas.index[0], label="model")
    n_shown = mo.ui.slider(10, 100, value=20, label="splits drawn")
    mo.hstack([single_model, n_shown], justify="start")
    return n_shown, single_model


@app.cell
def _(
    CELLS,
    FIGURES,
    TAG,
    all_results,
    cell_def,
    n_shown,
    np,
    pe,
    plt,
    single_model,
    split_seed,
    utils,
    within,
):
    _critical = all_results[(all_results["condition_type"] == "critical") & (all_results["model"] == single_model.value)]
    _order = (
        _critical[~_critical["overlay"]].groupby("phenomenon")["correct"].mean().sort_values(ascending=False).index.tolist()
    )
    _sources = sorted(_critical["source"].unique(), key=lambda s: s.startswith("baby"))
    _style = {s: ("^", pe.MODEL_COLORS[1]) if s.startswith("baby") else ("o", pe.INK) for s in _sources}
    _rng = np.random.default_rng(split_seed.value)
    _values = [("correct", "accuracy"), ("margin", "mean margin")]
    _w = within[within["model"] == single_model.value]

    _ncols = len(_order)
    _fig, _axes = plt.subplots(len(_values), _ncols, figsize=(2.6 * _ncols, 2.9 * len(_values)), squeeze=False)
    for _row, (_value, _title) in enumerate(_values):
        for _col, _phen in enumerate(_order):
            _ax = _axes[_row, _col]
            _lines, _all = [], []
            for _source in _sources:
                _d = _critical[(_critical["phenomenon"] == _phen) & (_critical["source"] == _source)]
                _a, _b, _labels = pe.within_model_halves(_d, CELLS, _value, n_shown.value, _rng)
                if not _labels:
                    continue
                _marker, _color = _style[_source]
                _ax.scatter(_a.ravel(), _b.ravel(), marker=_marker, s=14, color=_color, alpha=0.18, linewidth=0, zorder=3)
                _all += [_a.min(), _a.max(), _b.min(), _b.max()]
                _tag = "baby" if _source.startswith("baby") else "reg"
                _med = _w.loc[(_w["source"] == _source) & (_w["phenomenon"] == _phen) & (_w["value"] == _value), "reliability"]
                if len(_labels) >= 3 and len(_med) and np.isfinite(_med.iloc[0]):
                    _ac, _bc = _a - _a.mean(axis=0), _b - _b.mean(axis=0)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        _r = (_ac * _bc).sum(axis=0) / np.sqrt((_ac ** 2).sum(axis=0) * (_bc ** 2).sum(axis=0))
                    _lines.append(f"{_tag}: SB={_med.iloc[0]:.2f}, mean r={np.nanmean(_r):.2f}")
                else:
                    _lines.append(f"{_tag}: {len(_labels)} cells, no SB")
            if _all:
                _lo, _hi = min(_all), max(_all)
                _pad = max((_hi - _lo) * 0.15, 0.01)
                _lim = (_lo - _pad, _hi + _pad)
                _ax.plot(_lim, _lim, color=pe.MUTED, linestyle=":", linewidth=0.9, zorder=1)
                _ax.set_xlim(_lim)
                _ax.set_ylim(_lim)
                _ax.set_aspect("equal")
            _ax.text(0.03, 0.97, "\n".join(_lines), transform=_ax.transAxes, va="top", fontsize=7, color=pe.INK)
            _ax.tick_params(labelsize=7)
            if _row == 0:
                _ax.set_title(_phen, fontsize=10, color=pe.INK)
            if _col == 0:
                _ax.set_ylabel(f"{_title}\nhalf B", color=pe.MUTED)
            _ax.set_xlabel("half A", color=pe.MUTED, fontsize=8)
            pe.style_axes(_ax)
    _handles = [plt.Line2D([], [], marker=_style[s][0], linestyle="none", color=_style[s][1], label=s) for s in _sources]
    _fig.legend(handles=_handles, frameon=False, loc="lower center", ncol=len(_handles), bbox_to_anchor=(0.5, -0.04))
    _fig.suptitle(f"{single_model.value}: per-cell half scores over {n_shown.value} random splits "
                  f"(cell = {cell_def.selected_key}), critical", color=pe.INK, x=0.01, ha="left")
    _fig.tight_layout()
    utils.save_figure(_fig, str(FIGURES / f"{TAG}plot_within_model_scatter_{single_model.value}.png"))
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Entailment and Projection wordings, and follow-up scoring

    `benchmark/scripts/make_sem_versions.py` rewrites the Entailment/Projection rows in each of
    the six wordings from `sentences_new.csv` and expands them into
    `benchmark/data/sem_versions/pairs_sem_<name>.csv` / `pairs_pairwise_sem_<name>.csv`:
    **and_clause** `John knows it is raining, and it is not raining.`, **contrast_clause** `.., but it is
    not raining.`, **fact_first_clause** `It is not raining, but John knows ..`, **dialogue** `A: It is
    not raining. B: John knows ..`, **two_sentence** `John knows it is raining. It is not raining.`,
    **fact_first_two_sentence** `It is not raining. John knows ..`. Polar has no contrast_clause, and
    Projection's two_sentence is its and_clause. `scripts/eval_sem_versions.py` scores each twice: the
    whole item (**full**), and the follow-up alone given everything before it as context
    (**follow-up**, `eval.py --score-target followup`: the B turn, the second sentence, or the
    `, and`/`, but` clause). Dotted line: chance.
    """)
    return


@app.cell
def _(EVAL_DIR, ROOT, pd, pe):
    SEM_VERSIONS = ["and_clause", "contrast_clause", "fact_first_clause", "dialogue", "two_sentence", "fact_first_two_sentence"]

    def _load_sem():
        _frames = []
        for _design, _stem in [("differences", "pairs_sem_"), ("pairwise", "pairs_pairwise_sem_")]:
            for _v in SEM_VERSIONS:
                _pairs_file = ROOT / "benchmark" / "data" / "sem_versions" / f"{_stem}{_v}.csv"
                if not _pairs_file.exists():
                    continue
                _expected = pd.read_csv(_pairs_file, keep_default_na=False, na_values=[])
                for _scoring in ("full", "followup"):
                    _prefix = "sem_versions/" + ("followup_" if _scoring == "followup" else "") + pe.output_prefix(str(_pairs_file), False)
                    for _dir in sorted(p for p in EVAL_DIR.iterdir() if p.is_dir()):
                        _path = _dir / f"{_prefix}eval_results.csv"
                        if not _path.exists() or pe.is_stale(str(EVAL_DIR), _prefix, _dir.name, _expected):
                            continue
                        _frames.append(pd.read_csv(_path, keep_default_na=False, na_values=[]).assign(
                            model=pe.MODEL_DISPLAY_NAMES.get(_dir.name, _dir.name),
                            design=_design, version=_v, scoring=_scoring,
                        ))
        return pd.concat(_frames, ignore_index=True)

    sem_versions = _load_sem()
    sem_versions["condition"] = sem_versions["phenomenon"] + ": " + sem_versions["subtype"]
    sem_acc = (
        sem_versions.groupby(["design", "scoring", "condition", "version", "model"])["correct"]
        .agg(accuracy="mean", n="count").reset_index()
    )
    sem_acc["version"] = pd.Categorical(sem_acc["version"], SEM_VERSIONS, ordered=True)
    sem_acc.pivot_table(index=["design", "condition", "version"], columns=["scoring", "model"], values="accuracy", observed=True).round(2)
    return SEM_VERSIONS, sem_acc, sem_versions


@app.cell
def _(FIGURES, SEM_VERSIONS, palette, pe, plt, sem_acc, utils):
    def plot_sem_versions(design):
        _d = sem_acc[sem_acc["design"] == design]
        _conditions = sorted(_d["condition"].unique())
        _scorings = ["full", "followup"]
        _versions = SEM_VERSIONS
        _ticks = ["and\nclause", "contrast\nclause", "fact-first\nclause", "dialogue", "two\nsentence", "fact-first\ntwo sent."]
        _fig, _axes = plt.subplots(len(_conditions), 2, figsize=(11, 2.8 * len(_conditions)), sharex=True, sharey=True, squeeze=False)
        for _r, _cond in enumerate(_conditions):
            for _c, _scoring in enumerate(_scorings):
                _ax = _axes[_r, _c]
                for _model, _g in _d[(_d["condition"] == _cond) & (_d["scoring"] == _scoring)].groupby("model"):
                    _g = _g.set_index("version").reindex(_versions)
                    _ax.plot(range(6), _g["accuracy"], marker="o", markersize=6, linewidth=2,
                             color=palette.get(_model, pe.MUTED), label=_model, markeredgecolor="white", markeredgewidth=1)
                _ax.axhline(0.5, color=pe.MUTED, linestyle=":", linewidth=0.9)
                _ax.set_ylim(0, 1.03)
                _ax.set_xticks(range(6), _ticks, fontsize=7)
                if _r == 0:
                    _ax.set_title("full item" if _scoring == "full" else "follow-up given context", fontsize=10, color=pe.INK)
                if _c == 0:
                    _ax.set_ylabel(f"{_cond}\naccuracy", color=pe.MUTED, fontsize=9)
                pe.style_axes(_ax)
        _axes[0, -1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
        _fig.suptitle(f"Entailment/Projection by wording ({design}), critical", color=pe.INK, x=0.01, ha="left")
        _fig.tight_layout()
        _prefix = "" if design == "differences" else "pairwise_"
        utils.save_figure(_fig, str(FIGURES / f"{_prefix}plot_sem_versions.png"))
        return _fig

    plot_sem_versions("differences")
    return (plot_sem_versions,)


@app.cell
def _(plot_sem_versions):
    plot_sem_versions("pairwise")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### By subcondition

    The same accuracies split by the sets' manipulated features: tense, matrix subject
    person, or both (present first person is excluded for Entailment and Projection-negation,
    and first person entirely for polar, as Moore-paradox / self-question sets). Each point
    is only 14-34 assertions, so differences of ~0.15 between panels are within noise; n is
    in each panel's corner.
    """)
    return


@app.cell
def _(mo):
    sub_split = mo.ui.dropdown(
        {"tense": ["tense"], "person": ["matrix_subj_category"], "tense x person": ["tense", "matrix_subj_category"]},
        value="tense", label="split by",
    )
    sub_design = mo.ui.dropdown(["differences", "pairwise"], value="differences", label="design")
    sub_scoring = mo.ui.dropdown({"full item": "full", "follow-up given context": "followup"}, value="full item", label="scoring")
    mo.hstack([sub_split, sub_design, sub_scoring], justify="start")
    return sub_design, sub_scoring, sub_split


@app.cell
def _(
    FIGURES,
    SEM_VERSIONS,
    palette,
    pd,
    pe,
    plt,
    sem_versions,
    sub_design,
    sub_scoring,
    sub_split,
    utils,
):
    _keys = sub_split.value
    _person = {"first_person": "1st", "second_person": "2nd", "third_person": "3rd"}
    _d = sem_versions[(sem_versions["design"] == sub_design.value) & (sem_versions["scoring"] == sub_scoring.value)].copy()
    _d["split"] = _d[_keys].apply(lambda r: " ".join(_person.get(v, v) for v in r), axis=1)
    _acc = _d.groupby(["condition", "split", "version", "model"])["correct"].agg(accuracy="mean", n="count").reset_index()
    _conditions = sorted(_acc["condition"].unique())
    _splits = sorted(_acc["split"].unique(), key=lambda s: (s.split()[0] != "present", s))
    _ticks = ["and\nclause", "contrast\nclause", "fact-first\nclause", "dialogue", "two\nsentence", "fact-first\ntwo sent."]
    _fig, _axes = plt.subplots(len(_conditions), len(_splits), figsize=(3.3 * len(_splits) + 1.8, 2.5 * len(_conditions)),
                               sharex=True, sharey=True, squeeze=False)
    for _r, _cond in enumerate(_conditions):
        for _c, _split in enumerate(_splits):
            _ax = _axes[_r, _c]
            _cell = _acc[(_acc["condition"] == _cond) & (_acc["split"] == _split)]
            for _model, _g in _cell.groupby("model"):
                _g = _g.set_index("version").reindex(SEM_VERSIONS)
                _ax.plot(range(len(SEM_VERSIONS)), _g["accuracy"], marker="o", markersize=5, linewidth=1.8,
                         color=palette.get(_model, pe.MUTED), label=_model, markeredgecolor="white", markeredgewidth=0.8)
            _ax.axhline(0.5, color=pe.MUTED, linestyle=":", linewidth=0.9)
            if _cell.empty:
                _ax.text(0.5, 0.5, "excluded", transform=_ax.transAxes, ha="center", va="center", color=pe.MUTED, fontsize=8)
            else:
                _n = _cell["n"]
                _ax.text(0.02, 0.03, f"n = {_n.min()}" + (f"-{_n.max()}" if _n.max() != _n.min() else ""),
                         transform=_ax.transAxes, fontsize=7, color=pe.MUTED)
            _ax.set_ylim(0, 1.03)
            _ax.set_xticks(range(len(SEM_VERSIONS)), _ticks, fontsize=6)
            if _r == 0:
                _ax.set_title(_split, fontsize=10, color=pe.INK)
            if _c == 0:
                _ax.set_ylabel(f"{_cond}\naccuracy", color=pe.MUTED, fontsize=8)
            pe.style_axes(_ax)
    _handles, _labels = next(((h, l) for h, l in (ax.get_legend_handles_labels() for ax in _axes.ravel()) if h), ([], []))
    _fig.legend(_handles, _labels, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 0.95), fontsize=8)
    _fig.suptitle(f"Entailment/Projection by wording and {sub_split.selected_key} ({sub_design.value}, "
                  f"{sub_scoring.selected_key}), critical", color=pe.INK, x=0.01, ha="left")
    _fig.tight_layout()
    _name = "_".join(k.replace("matrix_subj_category", "person") for k in _keys)
    _prefix = "" if sub_design.value == "differences" else "pairwise_"
    _suffix = "" if sub_scoring.value == "full" else "_followup"
    utils.save_figure(_fig, str(FIGURES / f"{_prefix}plot_sem_versions_by_{_name}{_suffix}.png"))
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Follow-up scoring on the full benchmark

    `pairs.csv` / `pairs_pairwise.csv` scored both ways, for every condition with a
    multi-sentence item (a B turn, a second sentence, or a sem/prag `, and`/`, but` clause;
    single-sentence items score the same under both). Grey line joins each model's full and
    follow-up accuracy.
    """)
    return


@app.cell
def _(EVAL_DIR, FIGURES, ROOT, models, palette, pd, pe, plt, utils):
    from scripts.eval import split_followup as _split

    def followup_compare(pairs_name, figure_name):
        _pairs_file = ROOT / "benchmark" / "data" / pairs_name
        _pairs = pd.read_csv(_pairs_file, keep_default_na=False, na_values=[])
        _multi = _pairs[[bool(_split(t, c)[0]) for t, c in zip(_pairs["sentence1"], _pairs["category"])]]
        _keep = set(_multi["assertion_id"])
        _base = pe.output_prefix(str(_pairs_file), False)
        _rows = []
        for _dir in sorted(p for p in EVAL_DIR.iterdir() if p.is_dir()):
            for _scoring, _prefix in [("full", _base), ("followup", "followup_" + _base)]:
                _path = _dir / f"{_prefix}eval_results.csv"
                if not _path.exists() or pe.is_stale(str(EVAL_DIR), _prefix, _dir.name, _pairs):
                    break
                _r = pd.read_csv(_path, keep_default_na=False, na_values=[])
                _r = _r[_r["assertion_id"].isin(_keep) & (_r["condition_type"] == "critical")]
                _rows.append(_r.assign(model=pe.MODEL_DISPLAY_NAMES.get(_dir.name, _dir.name), scoring=_scoring))
        _d = pd.concat(_rows, ignore_index=True)
        _d["condition"] = _d["phenomenon"] + ": " + _d["subtype"]
        _acc = _d.groupby(["model", "condition", "scoring"])["correct"].mean().unstack("scoring").dropna()
        _models = [m for m in models if m in _acc.index.get_level_values("model")]
        _conds = sorted(_acc.index.get_level_values("condition").unique(), reverse=True)
        _fig, _axes = plt.subplots(1, len(_models), figsize=(2.7 * len(_models) + 2.5, 0.42 * len(_conds) + 1.6), sharey=True, squeeze=False)
        for _ax, _model in zip(_axes[0], _models):
            _t = _acc.loc[_model].reindex(_conds)
            _y = range(len(_conds))
            _ax.hlines(_y, _t.min(axis=1), _t.max(axis=1), color=pe.MUTED, alpha=0.5, linewidth=1.5)
            _ax.scatter(_t["full"], _y, s=40, facecolor="white", edgecolor=palette.get(_model, pe.MUTED), linewidth=1.8, zorder=3, label="full")
            _ax.scatter(_t["followup"], _y, s=40, color=palette.get(_model, pe.MUTED), edgecolor="white", linewidth=1, zorder=3, label="follow-up")
            _ax.axvline(0.5, color=pe.MUTED, linestyle=":", linewidth=0.9)
            _ax.set_yticks(list(_y), _conds, fontsize=8)
            _ax.set_xlim(0, 1.03)
            _ax.set_title(_model, fontsize=9, color=pe.INK)
            _ax.set_xlabel("accuracy", color=pe.MUTED)
            pe.style_axes(_ax)
        _axes[0, -1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
        _fig.suptitle(f"{pairs_name}: full item (open) vs follow-up given context (filled), critical", color=pe.INK, x=0.01, ha="left")
        _fig.tight_layout()
        utils.save_figure(_fig, str(FIGURES / figure_name))
        return _fig, _acc

    followup_fig, followup_acc = followup_compare("pairs.csv", "plot_followup_vs_full.png")
    followup_fig
    return (followup_compare,)


@app.cell
def _(followup_compare):
    _fig, _ = followup_compare("pairs_pairwise.csv", "pairwise_plot_followup_vs_full.png")
    _fig
    return


if __name__ == "__main__":
    app.run()
