"""Parse every CHILDES utterance with a mental-verb form using CAIT (Padovani et al.): the SuPar
biaffine RoBERTa-large parser trained on UD_English-CHILDES, with CAIT's Stanza POS tagger
(SuPar predicts heads and relations only). Runs in its own environment (torch 2.5.1, the SuPar
fork, stanza 1.11.1; see cait_requirements in the README):

    cache/cait_env/bin/python scripts/cait_parse.py

Utterances with a mental-verb form are target_utterances, then cait_extra_utterances (a form with
a clitic, or a %mor mental-verb stem under another spelling); classify_cait needs
variant_targets(%gra rows) to count those spellings. Writes cache/childes_mental_verb_cait.parquet, one row per utterance: id, then the parallel
lists words, upos, heads, rels. Retraced words (I think [/] I think) are left out, as %gra leaves
them out. Parsing is resumable: finished chunks are kept in cache/childes_mental_verb_cait_chunks/,
and a rerun parses only the utterances whose input words changed. With --benchmark, parses the benchmark's think/know
single sentences instead (the notebook's known-answer check), into cache/benchmark_cait.parquet
with the sentence in place of id.
"""

import argparse
import pathlib
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import childes as ch  # noqa: E402

CACHE = ROOT / "cache"
MODEL = CACHE / "cait_model"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunk", type=int, default=5000)
    parser.add_argument("--limit", type=int, default=None, help="parse only the first N utterances (for timing)")
    parser.add_argument("--device", default="cpu", help="mps parses but SuPar's prediction step fails on it (torch 2.5.1)")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--ids", type=pathlib.Path, help="CSV with an `id` column: parse just those utterances, into cache/<file stem>_cait.parquet")
    args = parser.parse_args()

    import stanza
    import torch
    import supar.parser
    import supar.utils.field
    import supar.utils.transform
    from supar import Parser

    # SuPar hard-codes 'cuda' if available else 'cpu'; point it at args.device (e.g. Apple's mps)
    for cls in (supar.parser.Parser, supar.utils.field.Field, supar.utils.transform.Batch):
        cls.device = property(lambda self: args.device)

    if args.benchmark:
        import utils

        s = pd.read_csv(ROOT / "benchmark" / "data" / "sentences_with_variants.csv")
        s = s[s.matrix_verb.isin(["think", "know"]) & (s.paradigm == "single_sentence")].drop_duplicates("sentence")
        hits = pd.DataFrame({"id": s.sentence.to_numpy()})
        words = [ch.cait_input(utils.normative_to_childes_formatting(x).rstrip(" .?"), "question" if x.endswith("?") else "declarative") for x in s.sentence]
        name = "benchmark_cait"
    else:
        utterances = ch.load_utterances(CACHE)
        if args.ids:
            hits = utterances[utterances.id.isin(pd.read_csv(args.ids).id)].reset_index(drop=True)
            name = args.ids.stem + "_cait"
        else:
            # cait_extra_utterances come last, so adding them leaves the earlier chunks' contents unchanged
            hits = pd.concat([ch.target_utterances(utterances), ch.cait_extra_utterances(utterances, ch.load_target_tokens(CACHE))]).reset_index(drop=True)
            if args.limit:
                hits = hits.head(args.limit)
            name = "childes_mental_verb_cait" + ("_sample" if args.limit else "")
        drop = ch.retraced_positions(ch.load_target_tokens(CACHE))
        words = [ch.cait_input(g, t, drop.get(i, frozenset())) for i, g, t in zip(hits.id, hits.gloss, hits.type)]

    tagger = stanza.Pipeline("en", processors="tokenize,pos", tokenize_pretokenized=True, pos_model_path=str(MODEL / "en_childes_charlm_tagger.pt"),
                             use_gpu=args.device != "cpu", logging_level="WARN", pos_batch_size=3000)
    dep = Parser.load(str(MODEL / "brlc"))
    dep.model.to(args.device)

    chunks = CACHE / f"{name}_chunks"
    chunks.mkdir(exist_ok=True)
    start = time.time()
    parsed_rows = 0
    for begin in range(0, len(hits), args.chunk):
        path = chunks / f"{begin:07d}.parquet"
        ids, batch = hits.id.iloc[begin: begin + args.chunk].to_numpy(), words[begin: begin + args.chunk]
        old = pd.read_parquet(path) if path.exists() else None
        if old is not None and len(old) == len(batch) and (old.id.to_numpy() == ids).all():
            todo = [n for n, (w, b) in enumerate(zip(old.words, batch)) if list(w) != b]
            chunk = old
        else:
            todo, chunk = list(range(len(batch))), pd.DataFrame({"id": ids, "words": [None] * len(batch), "upos": None, "heads": None, "rels": None})
        if not todo:
            continue
        redo = [batch[n] for n in todo]
        upos = [[w.upos for w in s.words] for s in tagger(redo).sentences]
        parsed = dep.predict(redo, lang=None, verbose=False, batch_size=5000)
        chunk = chunk.astype(object)
        for n, w, p, s in zip(todo, redo, upos, parsed):
            chunk.at[n, "words"], chunk.at[n, "upos"], chunk.at[n, "heads"], chunk.at[n, "rels"] = w, p, list(s.arcs), list(s.rels)
        chunk.to_parquet(path)
        parsed_rows += len(todo)
        print(f"through {min(begin + args.chunk, len(hits))}/{len(hits)} utterances; parsed {parsed_rows}, {parsed_rows / (time.time() - start):.0f}/s", flush=True)
    out = CACHE / f"{name}.parquet"
    pd.concat([pd.read_parquet(p) for p in sorted(chunks.glob("*.parquet"))]).to_parquet(out)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
