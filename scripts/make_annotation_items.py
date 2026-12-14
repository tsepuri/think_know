"""Sample think/know tokens from CHILDES for human complement annotation.

Writes annotation/data/items.json (what the annotation app serves: the utterance, its discourse
context and which word to highlight) and annotation/data/items_key.csv (the %gra heuristic's
labels, kept out of the app so annotators never see them).

    python scripts/make_annotation_items.py --per-verb 300 --overlap 60
"""

import argparse
import re
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import childes as ch  # noqa: E402

CACHE = ROOT / "cache"
OUT = ROOT / "annotation" / "data"


def sample_tokens(tokens, verbs, per_verb, seed):
    """`per_verb` random tokens of each verb, as (utterance id, lemma, k, token_order), where k
    numbers a verb's tokens within its utterance in order."""
    target = tokens[tokens.stem.isin(verbs) & (tokens.part_of_speech == "verb")].sort_values(["utterance_id", "token_order"])
    target = target.assign(k=target.groupby(["utterance_id", "stem"]).cumcount())
    target = target.rename(columns={"utterance_id": "id", "stem": "lemma"})
    return target.groupby("lemma", group_keys=False).sample(per_verb, random_state=seed)


def highlight(gloss, token_order, lemma, k):
    """Index of the target verb among the gloss's whitespace words: the token's position when its
    word is a form of the verb there (a clitic split off: think's), or when it is another spelling
    (fink, knowed) and no form of any target verb; else the k-th form of the verb in the gloss."""
    words = gloss.lower().split()
    forms = set(ch.TARGET_FORMS[lemma])
    all_forms = {f for fs in ch.TARGET_FORMS.values() for f in fs}
    base = lambda w: re.sub(r"(n't|'s|'re|'ll|'ve|'d|'m)$", "", w)
    if 0 < token_order <= len(words):
        word = base(words[token_order - 1])
        if word in forms or word not in all_forms:
            return token_order - 1
    matches = [i for i, w in enumerate(words) if w in forms]
    return matches[min(k, len(matches) - 1)] if matches else None


def context(sample, utterances, before, after):
    """{utterance id: [(offset, speaker role, gloss, utterance type), ...]} for `before` turns before and `after` after."""
    position = sample[["id"]].drop_duplicates().merge(utterances[["id", "transcript_id", "utterance_order"]], on="id")
    offsets = np.arange(-before, after + 1)
    around = position.loc[position.index.repeat(len(offsets))].assign(offset=np.tile(offsets, len(position)))
    around["utterance_order"] += around.offset
    turns = around.merge(utterances[["transcript_id", "utterance_order", "speaker_role", "speaker_code", "gloss", "type"]], on=["transcript_id", "utterance_order"])
    turns = turns.sort_values(["id", "offset"])
    return {i: list(zip(g.offset, g.speaker_role.fillna(g.speaker_code), g.gloss, g.type)) for i, g in turns.groupby("id")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verbs", nargs="+", default=["think", "know"])
    parser.add_argument("--per-verb", type=int, default=300)
    parser.add_argument("--overlap", type=int, default=60, help="items every annotator labels, for inter-rater reliability")
    parser.add_argument("--before", type=int, default=8)
    parser.add_argument("--after", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    utterances = ch.load_utterances(CACHE)
    tokens = ch.load_target_tokens(CACHE)
    sample = sample_tokens(tokens, args.verbs, args.per_verb, args.seed)
    sample = sample.drop(columns="gloss").merge(utterances, on="id", how="left").sample(frac=1, random_state=args.seed).reset_index(drop=True)
    sample["item"] = [f"{lemma}-{i:04d}" for i, lemma in enumerate(sample.lemma)]
    # overlap items alternate between verbs so both are represented
    order = sample.groupby("lemma").cumcount().sort_values(kind="stable").index
    overlap = set(sample.loc[order[: args.overlap], "item"])
    turns = context(sample, utterances, args.before, args.after)

    items = []
    for row in sample.itertuples():
        items.append({
            "item": row.item,
            "lemma": row.lemma,
            "overlap": row.item in overlap,
            "words": row.gloss.split(),
            "target": highlight(row.gloss, row.token_order, row.lemma, row.k),
            "speaker": row.speaker_role,
            "age_years": None if np.isnan(row.target_child_age) else round(row.target_child_age / 365.25, 1),
            "type": row.type,
            "context": [{"offset": int(o), "speaker": s, "gloss": g, "type": t} for o, s, g, t in turns.get(row.id, []) if o != 0],
        })

    labels = ch.classify_gra(tokens[tokens.utterance_id.isin(sample.id)], set(sample.id[sample.type.map(ch.is_question_type)]))
    labels = labels.assign(k=labels.groupby(["id", "lemma"]).cumcount())
    key = sample[["item", "id", "lemma", "k", "corpus_name", "transcript_id", "speaker_role", "target_child_age", "gloss"]].merge(
        labels[["id", "lemma", "k", "category", "detail", "polar"]], on=["id", "lemma", "k"], how="left")
    key["overlap"] = key.item.isin(overlap)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.json").write_text(json.dumps(items, indent=1))
    key.to_csv(OUT / "items_key.csv", index=False)
    print(f"{len(items)} items ({len(overlap)} overlap) -> {OUT}")
    print(key.groupby("lemma").category.value_counts(dropna=False).unstack(0))


if __name__ == "__main__":
    main()
