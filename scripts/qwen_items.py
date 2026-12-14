"""Build the think/know tokens for Qwen to label (scripts/qwen_label.py), in the annotation site's
item format (the utterance, which word is the verb, its utterance type and the turns around it):

    annotation.jsonl    the 700 annotation items (annotation/data/items.json), to validate Qwen
                        against the coders
    disagreement.jsonl  every think/know token where %gra and CAIT give different categories and at
                        least one says declarative or interrogative (post hoc pipeline)
    agreement.jsonl     500 random tokens per verb x clausal category on which both parsers agree,
                        to see how often Qwen would overturn an agreed label

Corpus items are named <utterance id>:<lemma>:<k> (k numbers a verb's tokens in the utterance)
and carry both parsers' categories.

    python scripts/qwen_items.py   # -> cache/qwen/
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import childes as ch  # noqa: E402
from scripts.make_annotation_items import context, highlight  # noqa: E402

CACHE = ROOT / "cache"
CLAUSAL = ["declarative", "interrogative"]


def corpus_items(sample, utterances, tokens, before, after):
    """Annotation-format items for `sample` (verb rows with k, category_gra and category_cait)."""
    verb_tokens = tokens[tokens.utterance_id.isin(sample.id) & tokens.stem.isin(["think", "know"]) & (tokens.part_of_speech == "verb")]
    verb_tokens = verb_tokens.sort_values(["utterance_id", "token_order"])
    verb_tokens = verb_tokens.assign(k=verb_tokens.groupby(["utterance_id", "stem"]).cumcount()).rename(columns={"utterance_id": "id", "stem": "lemma"})
    sample = sample.merge(verb_tokens[["id", "lemma", "k", "token_order"]], on=["id", "lemma", "k"], how="left")
    turns = context(sample, utterances, before, after)
    items = []
    for row in sample.itertuples():
        target = highlight(row.gloss, int(row.token_order) if row.token_order == row.token_order else 0, row.lemma, row.k)
        if target is None:
            continue
        items.append({
            "item": f"{row.id}:{row.lemma}:{row.k}", "id": int(row.id), "lemma": row.lemma, "k": int(row.k),
            "category_gra": row.category_gra, "category_cait": row.category_cait,
            "words": row.gloss.split(), "target": target, "speaker": row.speaker_role, "type": row.type,
            "age_years": None if np.isnan(row.target_child_age) else round(row.target_child_age / 365.25, 1),
            "context": [{"offset": int(o), "speaker": s, "gloss": g, "type": t} for o, s, g, t in turns.get(row.id, []) if o != 0],
        })
    return items


def parses(utterances=None, tokens=None):
    """Every think/know token with both parsers' current (post hoc) categories, keyed by id, lemma, k."""
    utterances = ch.load_utterances(CACHE) if utterances is None else utterances
    tokens = ch.load_target_tokens(CACHE) if tokens is None else tokens
    k = lambda v: v[v.lemma.isin(["think", "know"])].assign(k=lambda d: d.groupby(["id", "lemma"]).cumcount())
    gra = k(ch.classify_gra_utterances(tokens, utterances))
    cait = k(ch.classify_cait(pd.read_parquet(CACHE / "childes_mental_verb_cait.parquet"), utterances))
    return gra.merge(cait[["id", "lemma", "k", "category"]], on=["id", "lemma", "k"], suffixes=("_gra", "_cait"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agreement-per-cell", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = CACHE / "qwen"
    out.mkdir(parents=True, exist_ok=True)

    annotation = json.loads((ROOT / "annotation" / "data" / "items.json").read_text())
    (out / "annotation.jsonl").write_text("".join(json.dumps(it) + "\n" for it in annotation))

    utterances = ch.load_utterances(CACHE)
    tokens = ch.load_target_tokens(CACHE)
    both = parses(utterances, tokens)

    disagree = both[(both.category_gra.isin(CLAUSAL) | both.category_cait.isin(CLAUSAL)) & (both.category_gra != both.category_cait)]
    agree = both[both.category_gra.isin(CLAUSAL) & (both.category_gra == both.category_cait)]
    agree = agree.groupby(["lemma", "category_gra"]).sample(args.agreement_per_cell, random_state=args.seed)
    for name, sample in (("disagreement", disagree), ("agreement", agree)):
        items = corpus_items(sample, utterances, tokens, 8, 4)
        (out / f"{name}.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
        print(f"{name}: {len(items):,} items ({len(sample) - len(items)} without a findable verb dropped)")
    print(f"annotation: {len(annotation)} items -> {out}")


if __name__ == "__main__":
    main()
