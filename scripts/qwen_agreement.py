"""How well Qwen's labels (scripts/qwen_label.py, fetched into cache/qwen/out/) match the coders,
next to %gra and CAIT (post hoc), and what Qwen says about the corpus tokens where the parsers
disagree. Qwen's (matrix, embedded) labels become one category the same way as the v2 coders'
(annotation_agreement.v2_category); for the v1 labels, so and none are ellipsis and discourse is
a parenthetical, as for the parsers.

    rsync -a node14-ccn2cluster:/data2/tsepuri/think_know_qwen/out/ cache/qwen/out/
    python scripts/qwen_agreement.py > annotation/results/qwen_agreement_<date>.txt
    python scripts/qwen_agreement.py --run out_v2   # another run's labels (cache/qwen/out_v2/)
"""

import argparse
import json
import pathlib
import sys
from types import SimpleNamespace

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import annotation_agreement as aa  # noqa: E402

QWEN = ROOT / "cache" / "qwen"
RESULTS = ROOT / "annotation" / "results"
CLAUSAL = list(aa.CLAUSAL)
PARSERS = {"gra": "%gra", "cait": "CAIT", "qwen": "Qwen"}
RUN = "out"


def qwen_labels(name):
    out = pd.read_json(QWEN / RUN / f"{name}.jsonl", lines=True)
    return out.assign(qwen=aa.v2_category(out.fillna("unclear")), qwen_polar=out.matrix == "polar_question")


def table(scored):
    return pd.DataFrame({PARSERS[p]: aa.scores(scored, p) for p in PARSERS})


def validation():
    qwen = qwen_labels("annotation")[["item", "qwen", "qwen_polar", "reason"]]
    v1 = aa.load_labels(SimpleNamespace(csv=sorted(RESULTS.glob("annotations_*.csv"))[-1])).merge(aa.parser_labels(), on="item")
    v1 = v1.merge(qwen.assign(qwen=qwen.qwen.replace(aa.TO_SHARED)), on="item")
    v2 = aa.v2_labels(sorted(RESULTS.glob("v2_*/annotations.jsonl"))[-1]).merge(aa.parser_labels(aa.TO_SHARED_V2), on="item").merge(qwen, on="item")
    key = pd.read_csv(ROOT / "annotation" / "data" / "items_key.csv")[["item", "gloss"]]
    for name, labels in (("v1 (random items)", v1[v1.source != "disagreement"]), ("v2 random items", v2[v2.source != "disagreement"])):
        scored = labels[labels.human != "unclear"]
        print(f"## {name}: {len(scored)} judgments of {scored.item.nunique()} items\n{table(scored).to_string()}\n")
        print(f"human (rows) vs Qwen (columns)\n{pd.crosstab(scored.human, scored.qwen, margins=True).to_string()}\n")

    picked = v2[(v2.source == "disagreement") & (v2.human != "unclear")]
    print(f"## v2 disagreement items: {len(picked)} judgments\n")
    right = picked.assign(**{f"{PARSERS[p]} right": picked[p] == picked.human for p in PARSERS})
    print(right.groupby(["stratum", "lemma"])[[f"{PARSERS[p]} right" for p in PARSERS]].agg(["sum", "size"]).to_string(), "\n")
    print("overall:", {PARSERS[p]: aa.proportion(picked[p] == picked.human) for p in PARSERS}, "\n")

    # items against each verb's usual category, where leaning on the verb would show
    both = pd.concat([v2.assign(set="v2"), v1.assign(set="v1")])
    both = both[both.human != "unclear"]
    print("## Items against the verb's usual category (all judgments, v1 and v2): recall of the coder's label")
    for lemma, category in (("think", "interrogative"), ("know", "declarative"), ("know", "discourse"), ("know", "parenthetical")):
        d = both[(both.lemma == lemma) & (both.human == category)]
        print(f"  {lemma} {category}: " + ", ".join(f"{PARSERS[p]} {aa.proportion(d[p] == d.human)}" for p in PARSERS))
    wrong = v2[(v2.human != "unclear") & (v2.qwen != v2.human)].merge(key, on="item")
    print(f"\n## v2 judgments Qwen gets wrong ({len(wrong)})")
    print(wrong[["item", "source", "human", "gra", "cait", "qwen", "gloss", "reason"]].to_string(index=False, max_colwidth=90), "\n")


def current_parses():
    """Both parsers' categories under the current rules (the items files keep the ones they were sampled with)."""
    from scripts.qwen_items import parses
    both = parses()
    return both.assign(item=both.id.astype(str) + ":" + both.lemma + ":" + both.k.astype(str))[["item", "category_gra", "category_cait"]]


def corpus():
    now = current_parses()
    items = lambda name: pd.read_json(QWEN / f"{name}.jsonl", lines=True)[["item", "lemma", "category_gra", "category_cait"]].merge(
        now, on="item", suffixes=("_sampled", ""))
    shared = lambda s: s.replace(aa.TO_SHARED_V2)
    dis = items("disagreement").merge(qwen_labels("disagreement")[["item", "qwen"]], on="item")
    dis = dis.assign(gra=shared(dis.category_gra), cait=shared(dis.category_cait))
    print(f"{int((dis.gra == dis.cait).sum())} sampled disagreements now agree under the current rules (dropped); "
          f"{len(set(now.item[(now.category_gra.isin(CLAUSAL) | now.category_cait.isin(CLAUSAL)) & (now.category_gra != now.category_cait)]) - set(dis.item))} "
          "new disagreements have no Qwen label\n")
    dis = dis[dis.gra != dis.cait]
    dis["sides_with"] = "neither"
    dis.loc[dis.qwen == dis.gra, "sides_with"] = "%gra"
    dis.loc[dis.qwen == dis.cait, "sides_with"] = "CAIT"
    print(f"## Corpus disagreements ({len(dis):,} tokens): whose label Qwen gives")
    top = dis.groupby(["lemma", "gra", "cait"]).size().sort_values(ascending=False).head(24).index
    cells = dis.set_index(["lemma", "gra", "cait"]).loc[top].reset_index()
    print(pd.crosstab([cells.lemma, cells.gra, cells.cait], cells.sides_with, margins=True).to_string(), "\n")
    print("Qwen's own label, top cells:")
    print(pd.crosstab([cells.lemma, cells.gra, cells.cait], cells.qwen).to_string(), "\n")

    agr = items("agreement").merge(qwen_labels("agreement")[["item", "qwen"]], on="item")
    print("## Agreement sample: how often Qwen overturns a label both parsers give")
    agr = agr[agr.category_gra == agr.category_cait]  # tokens the current rules relabel drop out
    for (lemma, category), d in agr.groupby(["lemma", "category_gra"]):
        print(f"  {lemma} {category}: {aa.proportion(d.qwen != category)}; Qwen says {d.qwen[d.qwen != category].value_counts().to_dict()}")

    print("\n## Corpus shares: parsers' label where they agree, Qwen's where they disagree on a clausal label")
    raw = pd.read_json(QWEN / "disagreement.jsonl", lines=True)[["item"]].merge(dis, on="item")
    print("  tokens changed by Qwen relative to each parser's own label:", {p: int((raw[p] != raw.qwen).sum()) for p in ("gra", "cait")})
    print("  (shares need every think/know token; the notebook computes them from parse_pairs)")

    print("\n## 2-of-3 majority (%gra, CAIT, Qwen) on the disagreements: tokens with no majority")
    none = dis[dis.sides_with == "neither"]
    print(f"  {len(none):,} of {len(dis):,} ({len(none) / len(dis):.1%})")
    print(none.groupby(["lemma", "gra", "cait", "qwen"]).size().sort_values(ascending=False).head(20).to_string())


def main():
    global RUN
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=RUN, help="directory under cache/qwen/ with the Qwen labels")
    RUN = parser.parse_args().run
    pd.set_option("display.width", 250)
    validation()
    if all((QWEN / RUN / f"{n}.jsonl").exists() for n in ("agreement", "disagreement")):
        corpus()


if __name__ == "__main__":
    main()
