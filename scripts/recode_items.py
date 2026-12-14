"""Queue controversial annotation items for a second coder, for inter-rater reliability where the
parsers disagree.

Writes annotation/data/recode.json: the unique (non-overlap) items whose think/know token is
controversial (%gra and CAIT disagree on declarative / interrogative / other), very controversial
first (no 2-of-3 majority with Qwen, so the pipeline falls back on CAIT), alternating with
non-controversial items one coder has labelled, for a baseline. The annotation server serves each
one, ahead of everything else, to every coder in RECODERS who hasn't labelled it, once another coder
has. Items one coder has already labelled come first; the rest join as they're labelled.

    python scripts/recode_items.py annotation/results/v2_2026-12-10/annotations.jsonl
    rsync annotation/data/recode.json stanford-cogsci.org:think_know_annotation_v2/data/   # then restart the server
"""

import argparse
import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import childes as ch  # noqa: E402

CACHE = ROOT / "cache"
DATA = ROOT / "annotation" / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("annotations", type=pathlib.Path, help="a copy of the server's data/annotations.jsonl (for the order only)")
    parser.add_argument("--non-controversial", type=int, default=None,
                        help="how many already-labelled non-controversial items to interleave (default: all)")
    args = parser.parse_args()

    items = pd.DataFrame(json.loads((DATA / "items.json").read_text()))[["item", "overlap"]]
    key = pd.read_csv(DATA / "items_key.csv")[["item", "id", "lemma", "k"]].merge(items, on="item")
    utterances, tokens = ch.load_utterances(CACHE), ch.load_target_tokens(CACHE)
    gra = ch.classify_gra_utterances(tokens, utterances)
    cait = ch.classify_cait(pd.read_parquet(CACHE / "childes_mental_verb_cait.parquet"), utterances, variants=ch.variant_targets(gra))
    think_know = ch.majority_verbs(gra, cait, ch.load_qwen_labels(CACHE))
    key = key.merge(think_know[["id", "lemma", "k", "category_gra", "category_cait", "vote"]], on=["id", "lemma", "k"], how="left")

    clausal = lambda s: s.where(s.isin(ch.CLAUSAL), "other")
    coders = pd.read_json(args.annotations, lines=True).groupby("item").annotator.nunique()
    key = key[~key.overlap].assign(
        controversial=clausal(key.category_gra.fillna("")) != clausal(key.category_cait.fillna("")),
        very=key.vote.eq("CAIT fallback"), coders=key.item.map(coders).fillna(0).astype(int))
    key = key[key.coders < 2].sort_values(["coders", "very"], ascending=False, kind="stable")
    # already labelled once: controversial and non-controversial alternate, so reliability builds on both;
    # then the unlabelled controversial ones, which become eligible as they're labelled
    hard, easy = key[key.controversial & (key.coders == 1)], key[~key.controversial & (key.coders == 1)]
    easy = easy.sample(frac=1, random_state=0).head(args.non_controversial)
    paired = pd.concat([hard.assign(_r=range(len(hard))), easy.assign(_r=[i + 0.5 for i in range(len(easy))])]).sort_values("_r")
    queue = pd.concat([paired, key[key.controversial & (key.coders == 0)]])

    (DATA / "recode.json").write_text(json.dumps(queue.item.tolist(), indent=1))
    print(f"{len(queue)} items -> {DATA / 'recode.json'}")
    print(queue.groupby(["controversial", "very", "coders"]).size().rename("items").to_string())


if __name__ == "__main__":
    main()
