"""Append think/know tokens where %gra and CAIT disagree to the annotation items, for the server to
serve before anything else. Existing items are left as they are, so labels already given keep
pointing at the same items. Post hoc pipeline on both parses, every speaker. Strata, with the
default number of items (100 in all):

    gra_interrog_cait_decl, gra_decl_cait_interrog: one parser says declarative, the other
        interrogative (13 per verb each);
    gra_interrog_cait_discourse, gra_discourse_cait_interrog: know only, one parser calls it the
        'you know what' turn of phrase and the other an interrogative complement (8 each);
    clausal_vs_none: one parser says declarative or interrogative, the other no complement (8 per verb);
    clausal_vs_matrix_wh: one says declarative or interrogative, the other a matrix wh-question (8 per verb).

New items get ids <lemma>-d000.., overlap false and source 'disagreement' in items.json and
items_key.csv (with both parsers' categories and the stratum). annotation_agreement.py scores
them separately from the random sample, so the accuracy estimates stay unbiased.

    python scripts/add_disagreement_items.py

--batch 2 appends a second set (ids continue from the last d-number), picked with Qwen's labels
(cache/qwen/out/, scripts/qwen_label.py) next to the parsers', shuffled together so the strata are
interleaved in the serving order:

    nomaj_decl_vs_interrog: one parser says declarative, the other interrogative, Qwen neither
        (no 2-of-3 majority on the clausal label);
    nomaj_three_way: declarative, interrogative and something else across %gra, CAIT and Qwen;
    qwen_overturns_agreed: both parsers agree on a clausal label and Qwen gives another (6 per
        verb x category, from Qwen's agreement sample);
    majority_vote: a random disagreement that a 2-of-3 majority settles, to estimate how often the
        majority is right.

    python scripts/add_disagreement_items.py --batch 2

--batch 3 appends 36 more three-way splits (nomaj_three_way_v2prompt, 18 per verb), picked with the
second Qwen prompt's labels (cache/qwen/out_v2/). The server serves disagreement items in items.json
order; the three-way strata were moved to the front of them by hand.

    python scripts/add_disagreement_items.py --batch 3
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
OUT = ROOT / "annotation" / "data"
CLAUSAL = ["declarative", "interrogative"]
# (stratum, lemmas, items per verb, test on the (%gra category, CAIT category) series)
STRATA = [
    ("gra_interrog_cait_decl", ["know", "think"], 13, lambda g, c: (g == "interrogative") & (c == "declarative")),
    ("gra_decl_cait_interrog", ["know", "think"], 13, lambda g, c: (g == "declarative") & (c == "interrogative")),
    ("gra_interrog_cait_discourse", ["know"], 8, lambda g, c: (g == "interrogative") & (c == "discourse")),
    ("gra_discourse_cait_interrog", ["know"], 8, lambda g, c: (g == "discourse") & (c == "interrogative")),
    ("clausal_vs_none", ["know", "think"], 8, lambda g, c: (g.isin(CLAUSAL) & (c == "none")) | ((g == "none") & c.isin(CLAUSAL))),
    ("clausal_vs_matrix_wh", ["know", "think"], 8, lambda g, c: (g.isin(CLAUSAL) & (c == "matrix_wh")) | ((g == "matrix_wh") & c.isin(CLAUSAL))),
]

# batch 2: (stratum, lemmas, items per verb, test on the clausal labels of %gra, CAIT and Qwen); pool
# 'disagreement' is every token where the parsers' categories differ, 'agreement' Qwen's agreement sample
BATCH2 = [
    ("nomaj_decl_vs_interrog", {"know": 12, "think": 10}, "disagreement",
     lambda g, c, q: g.isin(CLAUSAL) & c.isin(CLAUSAL) & (g != c) & (q == "other")),
    ("nomaj_three_way", {"know": 10, "think": 8}, "disagreement",
     lambda g, c, q: (g != c) & (q != g) & (q != c) & (q != "other")),
    ("qwen_overturns_agreed", {"know": 12, "think": 12}, "agreement", lambda g, c, q: (g == c) & (q != g)),
    ("majority_vote", {"know": 10, "think": 10}, "disagreement", lambda g, c, q: (g != c) & ((q == g) | (q == c))),
]

BATCH3 = [("nomaj_three_way_v2prompt", {"know": 18, "think": 18}, "disagreement", BATCH2[1][3])]
QWEN_RUN = {2: "out", 3: "out_v2"}


def clausal(s):
    """declarative, interrogative or other, on the shared scheme (parser matrix_wh is a matrix wh-question)."""
    return s.where(s.isin(CLAUSAL), "other")


def qwen_sample(both, key, seed, strata, run):
    sys.path.insert(0, str(ROOT / "scripts"))
    import qwen_agreement as qa
    qa.RUN = run
    both = both.assign(qitem=both.id.astype(str) + ":" + both.lemma + ":" + both.k.astype(str))
    picked = []
    for stratum, per_verb, pool_name, match in strata:
        names = pd.read_json(CACHE / "qwen" / f"{pool_name}.jsonl", lines=True)[["item"]]
        pool = both.merge(names.rename(columns={"item": "qitem"}), on="qitem").merge(
            qa.qwen_labels(pool_name)[["item", "qwen"]].rename(columns={"item": "qitem"}), on="qitem")
        g, c, q = clausal(pool.category_gra), clausal(pool.category_cait), clausal(pool.qwen)
        if pool_name == "agreement":
            pool = pool[pool.category_gra.isin(CLAUSAL)]
            g, c, q = g[pool.index], c[pool.index], q[pool.index]
        pool = pool[match(g, c, q) & ~pool.id.isin(key.id)]
        for lemma, n in per_verb.items():
            d = pool[(pool.lemma == lemma) & ~pool.id.isin(pd.concat(picked).id if picked else [])]
            if pool_name == "agreement":  # n spread over the clausal categories
                d = d.groupby("category_gra").sample(n // 2, random_state=seed)
            else:
                d = d.sample(min(n, len(d)), random_state=seed)
            picked.append(d.assign(stratum=stratum, pool=int((pool.lemma == lemma).sum())))
    return pd.concat(picked).drop_duplicates("id").sample(frac=1, random_state=seed).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--before", type=int, default=8)
    parser.add_argument("--after", type=int, default=4)
    parser.add_argument("--batch", type=int, choices=[1, 2, 3], default=1)
    args = parser.parse_args()

    items = json.loads((OUT / "items.json").read_text())
    key = pd.read_csv(OUT / "items_key.csv")
    strata = [s[0] for s in {1: STRATA, 2: BATCH2, 3: BATCH3}[args.batch]]
    if "stratum" in key and key.stratum.isin(strata).any():
        sys.exit(f"items.json already has batch {args.batch} disagreement items; not adding more")

    utterances = ch.load_utterances(CACHE)
    tokens = ch.load_target_tokens(CACHE)
    k = lambda v: v[v.lemma.isin(["think", "know"])].assign(k=lambda d: d.groupby(["id", "lemma"]).cumcount())
    gra = k(ch.classify_gra_utterances(tokens, utterances))
    cait = k(ch.classify_cait(pd.read_parquet(CACHE / "childes_mental_verb_cait.parquet"), utterances))
    both = gra.merge(cait[["id", "lemma", "k", "category", "detail"]], on=["id", "lemma", "k"], suffixes=("_gra", "_cait"))
    both = both[~both.id.isin(key.id)]

    if args.batch > 1:
        sample = qwen_sample(both, key, args.seed, BATCH2 if args.batch == 2 else BATCH3, QWEN_RUN[args.batch])
    else:
        sample = batch1_sample(both, args.seed)
    start = int(key.item[key.source.eq("disagreement")].str.extract(r"-d(\d+)$")[0].astype(int).max()) + 1 if "source" in key and key.source.eq("disagreement").any() else 0
    sample["item"] = [f"{lemma}-d{start + i:03d}" for i, lemma in enumerate(sample.lemma)]
    write(sample, items, key, utterances, tokens, args)


def batch1_sample(both, seed):
    picked = []
    for stratum, lemmas, n, match in STRATA:
        for lemma in lemmas:
            pool = both[(both.lemma == lemma) & match(both.category_gra, both.category_cait)]
            pool = pool[~pool.id.isin(pd.concat(picked).id if picked else [])]
            picked.append(pool.sample(min(n, len(pool)), random_state=seed).assign(stratum=stratum, pool=len(pool)))
    return pd.concat(picked).drop_duplicates("id").sample(frac=1, random_state=seed).reset_index(drop=True)


def write(sample, items, key, utterances, tokens, args):

    # each token's position, as make_annotation_items finds it: the k-th %mor verb token of the lemma
    verb_tokens = tokens[tokens.utterance_id.isin(sample.id) & tokens.stem.isin(["think", "know"]) & (tokens.part_of_speech == "verb")]
    verb_tokens = verb_tokens.sort_values(["utterance_id", "token_order"])
    verb_tokens = verb_tokens.assign(k=verb_tokens.groupby(["utterance_id", "stem"]).cumcount()).rename(columns={"utterance_id": "id", "stem": "lemma"})
    sample = sample.merge(verb_tokens[["id", "lemma", "k", "token_order"]], on=["id", "lemma", "k"], how="left")
    turns = context(sample, utterances, args.before, args.after)

    new_items = [{
        "item": row.item, "lemma": row.lemma, "overlap": False, "source": "disagreement",
        "words": row.gloss.split(),
        "target": highlight(row.gloss, int(row.token_order) if row.token_order == row.token_order else 0, row.lemma, row.k),
        "speaker": row.speaker_role,
        "age_years": None if np.isnan(row.target_child_age) else round(row.target_child_age / 365.25, 1),
        "type": row.type,
        "context": [{"offset": int(o), "speaker": s, "gloss": g, "type": t} for o, s, g, t in turns.get(row.id, []) if o != 0],
    } for row in sample.itertuples()]
    assert all(it["target"] is not None for it in new_items)

    new_key = sample.assign(category=sample.category_gra, detail=sample.detail_gra, overlap=False, source="disagreement")[
        [c for c in key.columns if c not in ("source", "stratum", "category_cait", "detail_cait", "qwen")]
        + ["source", "stratum", "category_cait", "detail_cait"] + (["qwen"] if "qwen" in sample else [])]
    key = pd.concat([key.assign(source=key.get("source", "random")), new_key], ignore_index=True)

    (OUT / "items.json").write_text(json.dumps(items + new_items, indent=1))
    key.to_csv(OUT / "items_key.csv", index=False)
    print(f"{len(new_items)} disagreement items added ({len(items) + len(new_items)} in all) -> {OUT}")
    print(sample.groupby(["stratum", "lemma"]).agg(items=("item", "size"), pool=("pool", "first")))


if __name__ == "__main__":
    main()
