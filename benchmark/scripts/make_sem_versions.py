"""Write one sentences file per Entailment/Projection wording, from the columns of
sentences_new.csv's sem/prag rows, and expand each into pairs:

  and_clause               'John thinks it is raining, and it is not raining.'   (sentences.csv's own)
  contrast_clause          'John thinks it is raining, but it is not raining.'   (and/but marks the expected contrast)
  fact_first_clause        'It is not raining, but John thinks it is raining.'   (the fact first)
  dialogue                 'A: It is not raining. B: John thinks it is raining.'
  two_sentence             'John thinks it is raining. It is not raining.'
  fact_first_two_sentence  'It is not raining. John thinks it is raining.'

(the columns of sentences_new.csv, in that order). Projection rows follow the same
layout with 'doesn't think' / 'Does John think ..?'. Polar has no contrast_clause
wording, so that one has Entailment and negation only; Projection's and_clause and
two_sentence are the same sentences. Every other column is copied, and each file runs
through generate_variants.py (--n-variants 0) and create_pairs.py, so everything lands in
benchmark/data/sem_versions/:

    sentences_<name>.csv  sentences_with_variants_<name>.csv
    pairs_sem_<name>.csv  pairs_pairwise_sem_<name>.csv

    python -m benchmark.scripts.make_sem_versions            # all of it
    python -m benchmark.scripts.make_sem_versions --no-pairs # sentences files only

The embedded clause and its pronoun follow-up ('the store is open' / 'it is open') come
from each seed's Entailment and_clause row. Wherever the fact stands first, it takes the
full clause and the matrix clause gets the pronoun one ('The store is not open, but
Mary thinks it is open.'). sentences_new.csv's fact_first_clause/dialogue Entailment
affirm rows repeat the deny row's 'It is not raining' (which would make affirm and deny
identical, or differ only by and/but), so affirm uses the affirmative clause, as in its
fact_first_two_sentence.
"""
import argparse
import os
import re
import subprocess
import sys

import pandas as pd

VERSIONS = ["and_clause", "contrast_clause", "fact_first_clause", "dialogue", "two_sentence", "fact_first_two_sentence"]
_V1 = re.compile(r"^(?P<subj>.+?) (?:thinks|knows) (?P<clause>.+), and (?P<pron>.+)\.$")


def negate(clause):
    """'the store is open' -> 'the store is not open'."""
    out = re.sub(r"\b(is|are)\b", r"\1 not", clause, count=1)
    if out == clause:
        raise ValueError(f"no copula to negate in {clause!r}")
    return out


def cap(text):
    return text[:1].upper() + text[1:]


def seed_clauses(df):
    """seed_id -> (clause, pronoun follow-up), parsed from the Entailment affirm rows."""
    rows = df[(df["phenomenon"] == "Entailment") & (df["continuation"] == "affirm")]
    seeds = {}
    for _, r in rows.iterrows():
        m = _V1.match(r["sentence"])
        if m is None:
            raise ValueError(f"can't parse Entailment v1 row: {r['sentence']!r}")
        seeds[r["seed_id"]] = (m["clause"], m["pron"])
    return seeds


def matrix(row):
    """The matrix clause as it reads mid-sentence ('Mary knows', 'Mary doesn't know',
    'does Mary know')."""
    s, v = row["matrix_subj"], row["matrix_verb"]
    if row["subtype"] == "polar":
        return f"does {s} {v}"
    if row["negation"] == "yes":
        return f"{s} doesn't {v}"
    return f"{s} {v}s"


def build(row, clause, pron, version):
    """The row's sentence in wording `version` (a VERSIONS name), or None if that wording
    doesn't exist."""
    affirm = row["continuation"] == "affirm"
    m = matrix(row)
    c_x = clause if affirm else negate(clause)
    p_x = pron if affirm else negate(pron)
    end = "?" if row["subtype"] == "polar" else "."
    if row["subtype"] == "cancelability":
        contrast = "and" if affirm else "but"
    elif row["subtype"] == "negation":
        contrast = "but" if affirm else "and"
    else:
        contrast = "and" if affirm else "but"
    first = f"{cap(m)} {clause}{end}"
    if version in ("and_clause", "two_sentence"):
        # Entailment's and_clause joins the clauses with ', and'; Projection's is two sentences
        if version == "and_clause" and row["subtype"] == "cancelability":
            return f"{cap(m)} {clause}, and {p_x}."
        return f"{first} {cap(p_x)}."
    if version == "contrast_clause":
        if row["subtype"] == "polar":
            return None
        return f"{cap(m)} {clause}, {contrast} {p_x}."
    if version == "fact_first_clause":
        return f"{cap(c_x)}, {contrast} {m} {pron}{end}"
    if version == "dialogue":
        return f"A: {cap(c_x)}. B: {cap(m)} {pron}{end}"
    if version == "fact_first_two_sentence":
        return f"{cap(c_x)}. {cap(m)} {pron}{end}"
    raise ValueError(version)


def expand(sentences_path, version, output_dir):
    """generate_variants.py + create_pairs.py for one wording's sentences file."""
    variants = os.path.join(output_dir, f"sentences_with_variants_{version}.csv")
    subprocess.run([sys.executable, "-m", "benchmark.scripts.generate_variants", "--n-variants", "0",
                    "--sentences", sentences_path, "--output", variants], check=True)
    subtypes = ["--subtypes", "cancelability", "negation"] if version == "contrast_clause" else []
    subprocess.run([sys.executable, "-m", "benchmark.scripts.create_pairs", "--phenomena", "Entailment", "Projection",
                    *subtypes, "--sentences", variants,
                    "--output", os.path.join(output_dir, f"pairs_sem_{version}.csv"),
                    "--pairwise-output", os.path.join(output_dir, f"pairs_pairwise_sem_{version}.csv")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sentences", default="benchmark/data/sentences.csv")
    parser.add_argument("--output-dir", default="benchmark/data/sem_versions")
    parser.add_argument("--no-pairs", action="store_true", help="write the sentences files only")
    args = parser.parse_args()

    df = pd.read_csv(args.sentences, keep_default_na=False, na_values=[], dtype=str)
    sem = df[df["phenomenon"].isin(["Entailment", "Projection"])]
    seeds = seed_clauses(sem)
    os.makedirs(args.output_dir, exist_ok=True)
    for version in VERSIONS:
        rows = []
        for _, r in sem.iterrows():
            clause, pron = seeds[r["seed_id"]]
            sentence = build(r, clause, pron, version)
            if sentence is not None:
                rows.append({**r, "sentence": sentence})
        out = pd.DataFrame(rows, columns=df.columns)
        if version == "and_clause":
            # sentences.csv's own wording; a mismatch means the templates drifted
            assert (out["sentence"].values == sem["sentence"].values).all(), "and_clause doesn't reproduce sentences.csv"
        path = os.path.join(args.output_dir, f"sentences_{version}.csv")
        out.to_csv(path, index=False)
        print(f"{version}: {len(out)} rows -> {path}")
        if not args.no_pairs:
            expand(path, version, args.output_dir)


if __name__ == "__main__":
    main()
