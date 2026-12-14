"""Inter-rater reliability of the think/know complement annotations, and how well the %gra and
CAIT parses (through classify_complement) match the human labels.

    python scripts/annotation_agreement.py --key ADMIN_KEY            # fetch the live export
    python scripts/annotation_agreement.py --csv annotation/results/annotations_2026-11-15.csv
    python scripts/annotation_agreement.py --v2 annotation/results/v2_2026-11-23/annotations.jsonl

v2 (think_know_annotation_v2) labels the matrix clause and the embedded complement separately;
see v2_labels for how they map onto the parsers' categories.

Human labels are the latest per (annotator, item). Parser scores pool every human judgment (an
overlap item counts once per coder), skip items labelled `unclear`, and count a token the parser
has no parse for as wrong. Both parsers' labels are recomputed with the current classify_complement,
for the original pipeline and with the post hoc fixes (retraced words, discourse know what/who,
uninverted polar questions): %gra from the token cache (classify_gra post_hoc=False / True, with
each item's utterance type from items.json), CAIT from cache/childes_mental_verb_cait_original.parquet
and cache/childes_mental_verb_cait.parquet (scripts/cait_parse.py).
95% intervals are Wilson intervals.
"""

import argparse
import io
import itertools
import json
import pathlib
import sys
import urllib.request

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import childes as ch  # noqa: E402

URL = "https://stanford-cogsci.org:8890/api/export.csv"
# human labels and classify_complement CATEGORIES on one scale: the rules' so and none are both
# ellipsis to annotators, matrix_wh is a matrix wh-question (stored as factive_island), and
# left_clause and discourse know what/who (you know what, it's raining) are parentheticals
TO_SHARED = {"so": "ellipsis", "none": "ellipsis", "matrix_wh": "matrix_wh_question", "left_clause": "parenthetical", "discourse": "parenthetical"}
HUMAN_TO_SHARED = {"factive_island": "matrix_wh_question"}
# v2 keeps so, none and discourse you know what apart; a matrix wh-question is its own category
# whatever its complement, as in v1
TO_SHARED_V2 = {"matrix_wh": "matrix_wh_question", "left_clause": "parenthetical"}
CLAUSAL = ("declarative", "interrogative")
PARSES = {"gra_original": "%gra original", "gra": "%gra post hoc", "cait_original": "CAIT original", "cait": "CAIT post hoc"}


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def item_mean(hits, items):
    """(score, k, n) with each item counted once: the mean over items of the share of that item's
    judgments that are hits. An item two coders labelled the same way scores 0 or 1 like any other;
    one they disagree on scores 0.5 for a source that matches either coder. k is the summed item
    scores (so it can end in .5) and n the number of items."""
    per = pd.DataFrame({"hit": np.asarray(hits, dtype=float), "item": np.asarray(items)}).groupby("item").hit.mean()
    return (per.mean() if len(per) else np.nan), per.sum(), len(per)


def cluster_ci(hits, items, n_boot=2000, seed=0, level=0.95):
    """95% interval for item_mean, resampling items (not judgments) with replacement, so double-coded
    items aren't counted as independent evidence. Where every hit is the same the bootstrap collapses
    to a point, so it falls back on Wilson with n = the number of items."""
    per = pd.DataFrame({"hit": np.asarray(hits, dtype=float), "item": np.asarray(items)}).groupby("item").hit.mean().to_numpy()
    if not len(per):
        return np.nan, np.nan
    if per.min() == per.max() and per[0] in (0.0, 1.0):
        return wilson(len(per) * per[0], len(per))
    idx = np.random.default_rng(seed).integers(0, len(per), (n_boot, len(per)))
    return tuple(np.percentile(per[idx].mean(1), [50 * (1 - level), 50 * (1 + level)]))


def item_f1(said, truth, items, n_boot=2000, seed=0):
    """(F1, lo, hi) for boolean `said` (the source gives the category) and `truth` (the coder does),
    each judgment weighted 1 / its item's number of judgments so every item counts once, with a 95%
    bootstrap interval over items."""
    said, truth = np.asarray(said, dtype=bool), np.asarray(truth, dtype=bool)
    codes, uniq = pd.factorize(pd.Series(np.asarray(items)))
    w = 1 / np.bincount(codes)[codes]
    f1 = lambda s, t, w: 2 * (w * (s & t)).sum() / max(2 * (w * (s & t)).sum() + (w * (s & ~t)).sum() + (w * (~s & t)).sum(), 1e-12)
    rows = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        r = np.concatenate([rows[i] for i in rng.integers(0, len(uniq), len(uniq))])
        boot.append(f1(said[r], truth[r], w[r]))
    return f1(said, truth, w), *np.nanpercentile(boot, [2.5, 97.5])


def proportion(hits):
    """'0.912 [0.85, 0.95] (n=120)' for a boolean Series."""
    k, n = int(hits.sum()), len(hits)
    lo, hi = wilson(k, n)
    return f"{k / n:.3f} [{lo:.2f}, {hi:.2f}] (n={n})" if n else "n=0"


def cohen_kappa(a, b):
    a, b = pd.Series(a).reset_index(drop=True), pd.Series(b).reset_index(drop=True)
    observed = (a == b).mean()
    expected = a.value_counts(normalize=True).mul(b.value_counts(normalize=True), fill_value=0).sum()
    return (observed - expected) / (1 - expected) if expected < 1 else np.nan


def load_labels(args):
    if args.csv:
        text = args.csv.read_text()
    else:
        with urllib.request.urlopen(f"{args.url}?key={args.key}") as response:
            text = response.read().decode()
    labels = pd.read_csv(io.StringIO(text))
    labels["polar"] = labels.polar.fillna(False).astype(bool)
    labels["human"] = labels.label.replace(HUMAN_TO_SHARED)
    return labels


def v2_labels(path):
    """Latest v2 label per (annotator, item) from a v2 annotations.jsonl, as `human` and `polar`:
    the embedded label, except that an unclear matrix or complement is unclear, the matrix
    'you know what' is discourse, and a matrix parenthetical or wh-question is that category
    (what do you think [__ will scare you]); polar is a polar-question matrix."""
    labels = pd.read_json(path, lines=True).sort_values("time").drop_duplicates(["annotator", "item"], keep="last")
    return labels.assign(human=v2_category(labels), polar=labels.matrix == "polar_question").reset_index(drop=True)


def v2_category(labels):
    """One category per row of v2 (matrix, embedded) labels, as v2_labels describes."""
    human = labels.embedded.where(labels.matrix != "you_know_what", "discourse")
    for matrix in ("parenthetical", "matrix_wh_question"):
        human = human.where(labels.matrix != matrix, matrix)
    return human.where((labels.matrix != "unclear") & (labels.embedded != "unclear"), "unclear")


def parser_labels(to_shared=TO_SHARED):
    """%gra and CAIT (category, detail, polar) per annotation item, categories mapped by `to_shared`."""
    key = pd.read_csv(ROOT / "annotation" / "data" / "items_key.csv")
    key = key.assign(source=key.get("source", "random"), stratum=key.get("stratum"))[["item", "id", "lemma", "k", "overlap", "source", "stratum"]]
    tokens = ch.load_target_tokens(ROOT / "cache")
    tokens = tokens[tokens.utterance_id.isin(key.id)]
    types = pd.DataFrame(json.loads((ROOT / "annotation" / "data" / "items.json").read_text()))[["item", "type"]].merge(key, on="item")
    questions = set(types.id[types.type.map(ch.is_question_type)])
    empty = pd.DataFrame({"id": [], "gloss": []})
    cait = lambda path, post_hoc: (lambda p: ch.classify_cait(p[p.id.isin(key.id)], empty, post_hoc))(pd.read_parquet(ROOT / "cache" / path))
    both = key
    for name, verbs in (("gra_original", ch.classify_gra(tokens, questions, post_hoc=False)), ("gra", ch.classify_gra(tokens, questions)),
                        ("cait_original", cait("childes_mental_verb_cait_original.parquet", False)), ("cait", cait("childes_mental_verb_cait.parquet", True))):
        verbs = verbs.assign(k=verbs.groupby(["id", "lemma"]).cumcount())[["id", "lemma", "k", "category", "detail", "polar"]]
        both = both.merge(verbs.rename(columns={"category": name, "detail": f"{name}_detail", "polar": f"{name}_polar"}), on=["id", "lemma", "k"], how="left")
    for parse in PARSES:
        both[parse] = both[parse].replace(to_shared).fillna("(no parse)")
        both[f"{parse}_polar"] = both[f"{parse}_polar"].fillna(False).astype(bool)
    return both


def reliability(labels):
    # every item both coders labelled: the overlap items, plus unique items queued for a second coder (data/recode.json)
    print("## Inter-rater reliability (items both coders labelled)\n")
    wide = labels.pivot(index="item", columns="annotator", values=["human", "polar"])
    for a, b in itertools.combinations(sorted(labels.annotator.unique()), 2):
        both = wide.dropna(subset=[("human", a), ("human", b)])
        x, y = both[("human", a)], both[("human", b)]
        print(f"{a} vs {b}, n={len(both)} items")
        print(f"  overall:       agreement {proportion(x == y)}, kappa {cohen_kappa(x, y):.3f}")
        for category in CLAUSAL:
            print(f"  {category + ':':<14} agreement {proportion((x == category) == (y == category))}, "
                  f"kappa {cohen_kappa(x == category, y == category):.3f} (coded {category}: {a} {(x == category).sum()}, {b} {(y == category).sum()})")
        clausal = x.isin(CLAUSAL) & (x == y)
        px, py = both.loc[clausal, ("polar", a)].astype(bool), both.loc[clausal, ("polar", b)].astype(bool)
        print(f"  polar (items both call the same clausal category): agreement {proportion(px == py)}, kappa {cohen_kappa(px, py):.3f}")
        disagree = both[x != y]
        if len(disagree):
            print("  disagreements:", ", ".join(f"{i} ({r[('human', a)]} / {r[('human', b)]})" for i, r in disagree.iterrows()))
        print()


def scores(scored, parse):
    """Rows of parser-vs-human scores for one parse."""
    rows = {"overall accuracy": proportion(scored[parse] == scored.human),
            "overall kappa": f"{cohen_kappa(scored.human, scored[parse]):.3f}"}
    for category in CLAUSAL:
        said, truth = scored[parse] == category, scored.human == category
        rows[f"{category} recall"] = proportion(said[truth])
        rows[f"{category} precision"] = proportion(truth[said])
    clausal = scored.human.isin(CLAUSAL)
    rows["polar accuracy (human clausal)"] = proportion((scored[f"{parse}_polar"] == scored.polar)[clausal])
    rows["polar recall"] = proportion(scored[f"{parse}_polar"][clausal & scored.polar])
    rows["polar precision"] = proportion(scored.polar[clausal & scored[f"{parse}_polar"]])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--key", help="the server's ADMIN_KEY")
    source.add_argument("--csv", type=pathlib.Path, help="a saved export instead of the live one")
    source.add_argument("--v2", type=pathlib.Path, help="a v2 annotations.jsonl (matrix + embedded labels)")
    parser.add_argument("--url", default=URL)
    args = parser.parse_args()
    pd.set_option("display.width", 200)

    labels = (v2_labels(args.v2) if args.v2 else load_labels(args)).merge(parser_labels(TO_SHARED_V2 if args.v2 else TO_SHARED), on="item")
    print(labels.groupby("annotator").agg(labels=("item", "size"), overlap=("overlap", "sum"), unsure=("unsure", "mean")).round(2), "\n")
    reliability(labels)

    # items picked because %gra and CAIT disagree (add_disagreement_items.py) would bias the accuracy
    # estimates, so they get their own section: which parser the coder sided with, per stratum
    picked = labels[(labels.source == "disagreement") & (labels.human != "unclear")]
    labels = labels[labels.source != "disagreement"]
    if len(picked):
        print(f"## Disagreement items ({len(picked)} judgments of {picked.item.nunique()} items; unclear dropped)\n")
        sided = picked.assign(gra_right=picked.gra == picked.human, cait_right=picked.cait == picked.human)
        print(sided.groupby(["stratum", "lemma"]).agg(n=("item", "size"), gra_right=("gra_right", "sum"), cait_right=("cait_right", "sum"),
                                                     neither=("gra_right", lambda s: int((~s & ~sided.loc[s.index, "cait_right"]).sum()))).to_string(), "\n")
        print(sided[["item", "annotator", "stratum", "human", "gra", "cait"]].to_string(index=False), "\n")

    scored = labels[labels.human != "unclear"]
    print(f"## Parsers vs. human labels ({len(scored)} judgments of {scored.item.nunique()} items; unclear dropped)\n")
    for subset, rows in [("all", scored), *((lemma, scored[scored.lemma == lemma]) for lemma in ("think", "know"))]:
        table = pd.DataFrame({name: scores(rows, parse) for parse, name in PARSES.items()})
        print(f"### {subset}\n{table.to_string()}\n")
    for parse, name in (("gra", "%gra post hoc"), ("cait", "CAIT post hoc")):
        print(f"### human (rows) vs {name} (columns)\n{pd.crosstab(scored.human, scored[parse], margins=True).to_string()}\n")
    wrong = scored[(scored.gra != scored.human) | (scored.cait != scored.human)]
    print(f"### items where either parser disagrees with the coder ({len(wrong)})")
    key = pd.read_csv(ROOT / "annotation" / "data" / "items_key.csv")[["item", "gloss"]]
    print(wrong.merge(key, on="item")[["item", "annotator", "human", "polar", "gra", "cait", "gloss"]].to_string(index=False, max_colwidth=70))


if __name__ == "__main__":
    main()
