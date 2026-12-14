"""plot eval results (from eval.py) across every model directory found in eval_output/.

Three figures:
  1. accuracy by phenomenon: a dark dot per phenomenon (mean across models, 95% bootstrap
     CI over assertions) plus a lighter colored dot per model, with critical and control
     panels side by side (always both, regardless of --condition).
  2. the same, broken down by group_id (each group is one phenomenon/subtype from pairs.csv).
  3. the hardest assertions (lowest mean margin across models): a dark dot per assertion
     (mean margin across models, 95% bootstrap CI over models) plus a lighter colored dot
     per model. A margin above 0 means the model got the assertion right.

With --overlay (e.g. benchmark/data/baby_pairs.csv), each model's results on that pairs file are
drawn as triangles next to its circle, matched by assertion_id; the dark mean dots and the
hardest-assertion ranking use the --pairs results only.

--pairs picks the benchmark version: each model's results are read from the files eval.py named
for it (eval.py's output_prefix, e.g. pairwise_eval_results.csv for pairs_pairwise.csv), and the
figures get the same prefix (pairwise_plot_accuracy_by_phenomenon.png; none for pairs.csv).
"""

import argparse
import glob
import os
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from scripts.eval import output_prefix

INK = "#0b0b0b"
MUTED = "#52514e"
# categorical slots 1-4 (blue, orange, aqua, yellow) from the dataviz reference palette
MODEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#800080", "#28EF1A", "#FF0909"]
MODEL_ALPHA = 0.7
MODEL_DISPLAY_NAMES = {
    "BabyLM-community_BabyLM-2026-Baseline-GPT2-Strict": "babylm-100m-gpt2",
    "BabyLM-community_babylm-baseline-100m-gpt-bert-causal-focus": "babylm-100m-gpt-bert",
    "meta-llama_Llama-3.1-8B": "llama-3.1-8B",
    "meta-llama_Llama-3.1-8B-Instruct": "llama-3.1-8B-instruct",
}
# eval.py --childes-format writes its outputs with this prefix
CHILDES_PREFIX = "childes_formatted_"
# --overlay results are plotted as triangles
OVERLAY_MARKER = "^"
N_BOOT = 10000
SEED = 0


def is_stale(eval_dir, prefix, model, pairs):
    """True if <model>/<prefix>pairs_scored.csv wasn't scored on the current pairs.csv
    (assertion ids get renumbered when pairs.csv is regenerated, so matching ids aren't enough)."""
    path = os.path.join(eval_dir, model, f"{prefix}pairs_scored.csv")
    if not os.path.exists(path):
        return False
    key = ["assertion_id", "rank", "sentence1", "sentence2"]
    scored = pd.read_csv(path, keep_default_na=False, na_values=[])[key]
    return not scored.sort_values(key).reset_index(drop=True).equals(
        pairs[key].sort_values(key).reset_index(drop=True)
    )


def load_results(eval_dir, pairs_path, overlay_path=None):
    """Stack every <model>/<prefix>eval_results.csv for `pairs_path` (and for `overlay_path`,
    flagged in the `overlay` column) into one long DataFrame with `model` and `overlay` columns,
    skipping results that were scored on an older version of their pairs file."""
    frames = []
    for overlay, pairs_file in [(False, pairs_path), (True, overlay_path)][:1 + bool(overlay_path)]:
        expected = pd.read_csv(pairs_file, keep_default_na=False, na_values=[])
        prefix = output_prefix(pairs_file, False)
        for path in sorted(glob.glob(os.path.join(eval_dir, "*", f"{prefix}eval_results.csv"))):
            model = os.path.basename(os.path.dirname(path))
            if is_stale(eval_dir, prefix, model, expected):
                print(f"warning: skipping {prefix}{model}: scored on a different {pairs_file} (re-run eval.py)")
                continue
            frames.append(pd.read_csv(path, keep_default_na=False, na_values=[]).assign(
                model=MODEL_DISPLAY_NAMES.get(model, model), overlay=overlay, source=os.path.basename(pairs_file),
            ))
    if not frames:
        raise SystemExit(f"No current <model>/{output_prefix(pairs_path, False)}eval_results.csv files found in {eval_dir}")
    return pd.concat(frames, ignore_index=True)


def assertion_labels(pairs_path):
    """Map assertion_id -> 'unique_id / rank 1 diff > rank 2 diff' text from pairs.csv."""
    pairs = pd.read_csv(pairs_path, keep_default_na=False, na_values=[])
    labels = {}
    for assertion_id, group in pairs.groupby("assertion_id"):
        group = group.sort_values("rank")
        top, bottom = group.iloc[0], group.iloc[-1]
        lhs = f"{top['sentence1']} - {top['sentence2']}"
        rhs = f"{bottom['sentence1']} - {bottom['sentence2']}" if len(group) > 1 else "0"
        labels[assertion_id] = (
            f"{top['unique_id']} ({top['comparison_type']}, {top['condition_type']})\n"
            + lhs
            + "\n> "
            + rhs
        )
    return labels


def add_group_labels(results, pairs_path):
    """Attach a `group` column (group_id, phenomenon, subtype) from pairs.csv by assertion_id."""
    pairs = pd.read_csv(pairs_path, keep_default_na=False, na_values=[])
    info = pairs.drop_duplicates("assertion_id").set_index("assertion_id")

    def label(row):
        subtype = f"\n{textwrap.fill(row['subtype'], 16)}" if row["subtype"] else ""
        return f"{row['group_id']}\n{row['phenomenon']}{subtype}"

    return results.assign(group=results["assertion_id"].map(info.apply(label, axis=1)))


def overlay_label(results):
    """Legend text for the triangles: the --overlay pairs file's name, or None if there are none."""
    return results.loc[results["overlay"], "source"].iloc[0] if results["overlay"].any() else None


def style_axes(ax):
    sns.despine(ax=ax, left=True, bottom=True)
    ax.tick_params(colors=MUTED, length=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def add_legend(ax, models, palette, mean_label, overlay_label=None, **legend_kwargs):
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=9, color=INK, label=mean_label)
    ] + [
        Line2D([], [], marker="o", linestyle="none", markersize=7, color=palette[m],
               alpha=MODEL_ALPHA, label=m)
        for m in models
    ]
    if overlay_label:
        handles.append(Line2D([], [], marker=OVERLAY_MARKER, linestyle="none", markersize=7,
                              color=MUTED, alpha=MODEL_ALPHA, label=overlay_label))
    ax.legend(handles=handles, frameon=False, labelcolor=MUTED, **legend_kwargs)


def draw_models(ax, data, models, palette, **kwargs):
    """One lighter dot per model: circles for --pairs results, triangles for --overlay
    ones. Both share hue_order, so a model's triangle is dodged to the same spot as its circle."""
    for overlay, marker in [(False, "o"), (True, OVERLAY_MARKER)]:
        subset = data[data["overlay"] == overlay]
        if subset.empty:
            continue
        sns.stripplot(
            data=subset, hue="model", hue_order=models, palette=palette, marker=marker,
            dodge=True, jitter=False, size=8, alpha=MODEL_ALPHA, edgecolor=INK, linewidth=0.4,
            legend=False, ax=ax, **kwargs,
        )


def draw_accuracy(ax, results, models, palette, by, order=None):
    """On ax: one dark mean dot + CI per `by` value (normative results only), with a lighter
    dot per model."""
    normative = results[~results["overlay"]]
    per_assertion = normative.groupby([by, "assertion_id"])["correct"].mean().reset_index()
    per_model = results.groupby([by, "model", "overlay"])["correct"].mean().reset_index()
    counts = results.groupby(by)["assertion_id"].nunique()
    if order is None:
        order = per_assertion.groupby(by)["correct"].mean().sort_values(ascending=False).index

    ax.axhline(1.0, color=MUTED, lw=0.6, ls=":")
    draw_models(ax, per_model, models, palette, x=by, y="correct", order=order)
    sns.pointplot(
        data=per_assertion, x=by, y="correct", order=order, linestyle="none",
        color=INK, markersize=9, errorbar=("ci", 95), n_boot=N_BOOT, seed=SEED, capsize=0.12,
        err_kws={"linewidth": 1.6}, ax=ax,
    )
    ax.set_xticks(
        range(len(order)),
        [f"{k}\n(n={counts[k]})" if k in counts else f"{k}\n(none)" for k in order],
    )
    ax.set_xlabel("")
    ax.set_ylabel("accuracy")
    # full 0-1 range, padded so dots at exactly 0 or 1 aren't clipped
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="x", visible=False)
    style_axes(ax)


def split_half_reliability(results, by="phenomenon", value="correct", n_splits=2000, seed=SEED):
    """Split-half reliability of each `by` group's score across models: split the group's assertions
    into two random halves, score every model on each half (mean `value`), correlate the two scores
    across models (Pearson) and step the correlation up to full length with Spearman-Brown,
    2r / (1 + r). Repeated over `n_splits` random splits; per (source, group) the median and the 2.5th
    and 97.5th percentiles over splits, and the share of splits where a half had no spread across
    models (r undefined, e.g. every model at ceiling). Each source (pairs file) is done separately."""
    rng = np.random.default_rng(seed)
    rows = []
    for (source, group), d in results.groupby(["source", by]):
        x = d.pivot_table(index="model", columns="assertion_id", values=value, aggfunc="mean")
        m, n = x.shape
        if m < 3 or n < 2:
            continue
        values, present = np.nan_to_num(x.to_numpy(float)), x.notna().to_numpy(float)
        # one row per split: True for the assertions in half A
        half_a = np.argsort(rng.random((n_splits, n)), axis=1) < n // 2
        scores = []
        for mask in (half_a, ~half_a):
            scores.append((values @ mask.T) / np.maximum(present @ mask.T, 1))  # models x splits
        a, b = (s - s.mean(axis=0) for s in scores)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (a * b).sum(axis=0) / np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0))
            sb = 2 * r / (1 + r)
        ok = np.isfinite(sb)
        rows.append({"source": source, by: group, "models": m, "assertions": n, "value": value,
                     "reliability": np.median(sb[ok]) if ok.any() else np.nan,
                     "lo": np.percentile(sb[ok], 2.5) if ok.any() else np.nan,
                     "hi": np.percentile(sb[ok], 97.5) if ok.any() else np.nan,
                     "half_r": np.median(r[ok]) if ok.any() else np.nan,
                     "undefined_share": 1 - ok.mean()})
    return pd.DataFrame(rows)


def within_model_halves(d, cells, value, n_splits, rng):
    """For one model's assertions `d` (one phenomenon, one source): split each cell's assertions
    (cells = the `cells` columns) into two random halves, stratified so every cell is halved, and
    return the per-cell mean `value` on each half as two (cells x splits) arrays and the cell labels.
    Cells with fewer than 2 assertions are dropped."""
    score = d.groupby(cells + ["assertion_id"])[value].mean()
    a, b, labels = [], [], []
    for cell, s in score.groupby(level=cells):
        v = s.to_numpy(float)
        k = len(v)
        if k < 2:
            continue
        in_a = np.argsort(rng.random((n_splits, k)), axis=1) < k // 2  # splits x assertions
        a.append((in_a * v).sum(axis=1) / (k // 2))
        b.append((~in_a * v).sum(axis=1) / (k - k // 2))
        labels.append(cell)
    return np.array(a), np.array(b), labels


def within_model_reliability(results, cells, by="phenomenon", value="correct", n_splits=2000, seed=SEED):
    """Split-half reliability within each model: how consistently a phenomenon's cells (e.g. sentence
    frame x contrast) come out easy or hard for that model. Per (source, model, `by` group), each
    cell's assertions are halved at random (`within_model_halves`), the cells' half-A and half-B
    scores are correlated across cells (Pearson), and stepped up with Spearman-Brown, 2r / (1 + r).
    Median and 2.5th / 97.5th percentiles over `n_splits` splits, plus the share of splits where r
    was undefined (every cell scored the same on a half, e.g. all at ceiling). Needs >= 3 cells."""
    rng = np.random.default_rng(seed)
    rows = []
    for (source, model, group), d in results.groupby(["source", "model", by]):
        a, b, labels = within_model_halves(d, cells, value, n_splits, rng)
        row = {"source": source, "model": model, by: group, "cells": len(labels),
               "assertions": d["assertion_id"].nunique(), "value": value}
        if len(labels) < 3:
            rows.append({**row, "reliability": np.nan, "lo": np.nan, "hi": np.nan, "half_r": np.nan,
                         "undefined_share": np.nan})
            continue
        a, b = a - a.mean(axis=0), b - b.mean(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (a * b).sum(axis=0) / np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0))
            sb = 2 * r / (1 + r)
        ok = np.isfinite(sb)
        rows.append({**row,
                     "reliability": np.median(sb[ok]) if ok.any() else np.nan,
                     "lo": np.percentile(sb[ok], 2.5) if ok.any() else np.nan,
                     "hi": np.percentile(sb[ok], 97.5) if ok.any() else np.nan,
                     "half_r": np.median(r[ok]) if ok.any() else np.nan,
                     "undefined_share": 1 - ok.mean()})
    return pd.DataFrame(rows)


def plot_accuracy_by_condition(results, models, palette, by, output, figsize, order):
    """Side-by-side panels, critical on the left and control on the right, sharing the y
    axis. The control panel only shows the `by` values that have control assertions, in
    the same order, and each panel's width is proportional to how many values it shows."""
    control = results[results["condition_type"] == "control"]
    control_order = [k for k in order if k in set(control[by])]
    fig, axes = plt.subplots(
        1, 2, figsize=figsize, sharey=True,
        gridspec_kw={"width_ratios": [len(order), max(len(control_order), 1)]},
    )
    for ax, condition, title, panel_order in zip(
        axes, ["critical", "control"], ["critical assertions", "control assertions"],
        [order, control_order],
    ):
        draw_accuracy(ax, results[results["condition_type"] == condition], models, palette, by, panel_order)
        ax.set_title(title, loc="left", color=INK)
    axes[1].set_ylabel("")
    add_legend(axes[1], models, palette, "mean across models (95% CI)",
               overlay_label=overlay_label(results), loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_hardest_assertions(results, models, palette, labels, top_n, output):
    """The top_n assertions with the lowest mean margin (normative results only): mean dot +
    CI, lighter dot per model."""
    normative = results[~results["overlay"]]
    all_hardest = normative.groupby("assertion_id")["margin"].mean().sort_values()
    ranked = all_hardest.rename("mean_margin").reset_index()
    ranked.insert(1, "label", ranked["assertion_id"].map(labels).str.replace("\n", " "))
    ranked.to_csv(os.path.splitext(output)[0] + ".csv", index=False)
    hardest_n = all_hardest.head(top_n).index.tolist()
    data = results[results["assertion_id"].isin(hardest_n)].copy()
    data["label"] = data["assertion_id"].map(labels)
    order = [labels[a] for a in hardest_n]

    fig, ax = plt.subplots(figsize=(14, 0.95 * top_n + 1.5))
    ax.axvline(0, color=INK, lw=1)
    draw_models(ax, data, models, palette, x="margin", y="label", order=order, orient="h")
    sns.pointplot(
        data=data[~data["overlay"]], x="margin", y="label", order=order, linestyle="none", color=INK,
        markersize=9, errorbar=("ci", 95), n_boot=N_BOOT, seed=SEED, capsize=0.12,
        err_kws={"linewidth": 1.6}, orient="h", ax=ax,
    )
    ax.set_xlim(right=max(data["margin"].max() + 0.1, 0.15))
    ax.set_xlabel("margin: rank 1 diff - rank 2 diff (log-prob per token); above 0 = correct")
    ax.set_ylabel("")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title(f"{top_n} hardest assertions (lowest mean margin)", loc="left", color=INK, pad=34)
    style_axes(ax)
    label = overlay_label(data)
    add_legend(ax, models, palette, "mean across models (95% CI)", overlay_label=label,
               loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(models) + 1 + bool(label))
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", default="eval_output")
    parser.add_argument("--pairs", default="benchmark/data/pairs.csv")
    parser.add_argument("--output-dir", default="figures")
    parser.add_argument(
        "--condition", choices=["critical", "control", "all"], default="critical",
        help="which assertions the hardest-assertions plot uses (default: critical, matching "
             "eval.py's headline accuracy); the accuracy plots always show both.",
    )
    parser.add_argument("--top-n", type=int, default=10, help="how many hardest assertions to plot.")
    parser.add_argument("--overlay", default=None, help="another pairs file (e.g. benchmark/data/baby_pairs.csv) "
                        "whose results are drawn as triangles, matched by assertion_id.")
    args = parser.parse_args()

    all_results = add_group_labels(load_results(args.eval_dir, args.pairs, args.overlay), args.pairs)
    results = (
        all_results if args.condition == "all"
        else all_results[all_results["condition_type"] == args.condition]
    )
    models = sorted(results["model"].unique())
    tag = output_prefix(args.pairs, False)
    palette = dict(zip(models, MODEL_COLORS))
    sns.set_theme(style="whitegrid", rc={"axes.edgecolor": MUTED, "grid.color": "#e4e3df"})

    # order phenomena by mean critical accuracy, shared by the critical and control panels
    critical = all_results[(all_results["condition_type"] == "critical") & ~all_results["overlay"]]
    phenomenon_order = (
        critical.groupby(["phenomenon", "assertion_id"])["correct"].mean()
        .groupby("phenomenon").mean().sort_values(ascending=False).index
    )
    plot_accuracy_by_condition(
        all_results, models, palette, "phenomenon",
        os.path.join(args.output_dir, f"{tag}plot_accuracy_by_phenomenon.png"), figsize=(15, 5.5),
        order=phenomenon_order,
    )
    group_order = all_results.sort_values("group")["group"].unique()
    plot_accuracy_by_condition(
        all_results, models, palette, "group",
        os.path.join(args.output_dir, f"{tag}plot_accuracy_by_group.png"), figsize=(24, 6.5),
        order=group_order,
    )
    plot_hardest_assertions(
        results, models, palette, assertion_labels(args.pairs), args.top_n,
        os.path.join(args.output_dir, f"{tag}plot_hardest_assertions.png"),
    )
    print(f"Wrote plots to {args.output_dir}")


if __name__ == "__main__":
    main()
