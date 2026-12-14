"""score pairs.csv (from create_pairs.py) with one or more causal LMs (gpt2 as a sanity
check that the pipeline works, plus Llama-3.1-8B base and instruct for a real read on
the phenomenon).

pairs.csv has one row per pair (sentence1, sentence2), grouped into assertions
via `assertion_id`, each row tagged with a `rank` (1 = the genuine
grammatical contrast, 2 = no contrast expected):
  - comparison "direct":      1 pair, rank 1. assertion holds if logP(sentence1) > logP(sentence2).
  - comparison "differences": 2 pairs, rank 1 and rank 2. assertion holds if
                                   (logP(rank1.sentence1) - logP(rank1.sentence2))
                                   > (logP(rank2.sentence1) - logP(rank2.sentence2))

by default each assertion is currently scored as 1 (holds) or 0 (fails); results are then
averaged across everything except phenomenon (and subtype/matrix_type in the more
detailed breakdown). "control" assertions (condition_type == "control") are
placed in separate buckets for now but could be merged.

each model's outputs go in <output-dir>/<model>/ (pairs_scored.csv, eval_results.csv,
eval_summary.json), named with a prefix for the run's inputs (see output_prefix).
"""

# TODO: think about switching to minicons
import argparse
import json
import os
import re

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import normative_to_childes_formatting

# TODO: add SLOR

# fields to include in results file and for grouping
METADATA_FIELDS = [
    "category", "phenomenon", "subtype", "seed_id", "comparison_type", "condition_type",
    "tense", "negation", "matrix_subj_category", "matrix_subj", "matrix_type",
    "unique_id",
]

def load_pairs(path):
    """Read pairs.csv (from create_pairs.py) into a DataFrame."""
    return pd.read_csv(path, keep_default_na=False, na_values=[])

def token_logprobs(text, model, tokenizer, device):
    """(token ids, log-probs) for every token of `text`, each conditioned on BOS plus the
    tokens before it.

    Tokenizers disagree on special tokens (gpt2 adds none, so its first word would only be
    conditioned on and never scored; the BabyLM GPT-2 appends </s>, adding a large, noisy
    term), so we tokenize without them and prepend BOS ourselves: every model then scores
    exactly the sentence's own tokens. gpt2 has no separate BOS and uses <|endoftext|>,
    which is its bos_token.
    """
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    if bos is None:
        raise ValueError(f"{tokenizer.name_or_path} has no BOS or EOS token to condition on")
    input_ids = torch.tensor([[bos] + tokenizer(text, add_special_tokens=False).input_ids], device=device)
    with torch.no_grad():
        # logits computed ourselves rather than via labels=: some remote-code models (e.g.
        # BabyLM GPT-BERT) implement labels= without the causal shift
        logits = model(input_ids, return_dict=True).logits[0, :-1].float()
    targets = input_ids[0, 1:]
    return targets, torch.log_softmax(logits, dim=-1).gather(1, targets[:, None])[:, 0]


# --score-target followup: where a multi-sentence item's follow-up starts. A second turn
# ('A: .. B: ..', with the 'B:' label in the context) or a second sentence ('.. It is not raining.') anywhere; a second clause
# joined by ', and'/', but' only in sem/prag items, whose conditions are built as a
# clause plus a follow-up ('John knows it is raining, and it is not raining.') - in a
# syntax item a comma is part of the structure under test.
_TURN = re.compile(r"(?<=B:) ")
_SENTENCE = re.compile(r"(?<=[.?!]) (?=[A-Z])")
_CLAUSE = re.compile(r"(?<=,) (?=(?:and|but) )")


def split_followup(text, category=""):
    """(context, target) with context + target == text and target starting at the last
    follow-up boundary (the space before it goes with the target, so it tokenizes as it
    would mid-sentence), or ("", text) for a single-sentence item."""
    patterns = [_TURN, _SENTENCE] + ([_CLAUSE] if category == "sem/prag" else [])
    for pattern in patterns:
        starts = [m.start() for m in pattern.finditer(text)]
        if starts:
            return text[:starts[-1]], text[starts[-1]:]
    return "", text


def target_logprob(context, target, model, tokenizer, device):
    """Mean log-probability per token of `target`, each token conditioned on BOS, all of
    `context` and the target tokens before it. Context and target are tokenized
    separately, so the boundary always falls between tokens (the target starts with
    a space, which BPE tokenizers attach to its first word, as they would in the full
    text)."""
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    if bos is None:
        raise ValueError(f"{tokenizer.name_or_path} has no BOS or EOS token to condition on")
    context_ids = tokenizer(context, add_special_tokens=False).input_ids if context else []
    target_ids = tokenizer(target, add_special_tokens=False).input_ids
    input_ids = torch.tensor([[bos] + context_ids + target_ids], device=device)
    with torch.no_grad():
        logits = model(input_ids, return_dict=True).logits[0, :-1].float()
    targets = input_ids[0, 1:]
    logprobs = torch.log_softmax(logits, dim=-1).gather(1, targets[:, None])[:, 0]
    return logprobs[len(context_ids):].mean().item()


def sentence_logprob(text, model, tokenizer, device):
    """Mean log-probability per token, i.e. length-normalized.

    Paired sentences are not guaranteed to tokenize to the same length (e.g.
    "whether" vs "that", "the rumor is about Mary" vs "the rumor about Mary"
    token counts can differ by 1-2 between a pair's two sentences). Comparing raw summed
    log-probability would then favor the shorter sentence regardless of grammaticality,
    so we normalize by token count.
    """
    _, logprobs = token_logprobs(text, model, tokenizer, device)
    return logprobs.mean().item()


def sentence_category(pairs_df):
    """text -> category, for split_followup."""
    long = pd.concat([
        pairs_df[["sentence1", "category"]].set_axis(["text", "category"], axis=1),
        pairs_df[["sentence2", "category"]].set_axis(["text", "category"], axis=1),
    ])
    return dict(zip(long["text"], long["category"]))


def build_logprob_cache(pairs_df, model, tokenizer, device, score_target="full"):
    """Score every distinct sentence text once and cache the result.

    The same sentence text can appear in many rows (shared across condition_types, or
    reused as e.g. both a minuend and a subtrahend sentence), so scoring by unique text
    avoids redundant forward passes. With score_target="followup", a multi-sentence
    item is scored on its follow-up only, given the rest as context (split_followup);
    a single-sentence item is still scored whole.
    """
    texts = pd.unique(pd.concat([pairs_df["sentence1"], pairs_df["sentence2"]]))
    if score_target == "full":
        return {text: sentence_logprob(text, model, tokenizer, device) for text in texts}
    categories = sentence_category(pairs_df)
    return {
        text: target_logprob(*split_followup(text, categories.get(text, "")), model, tokenizer, device)
        for text in texts
    }


def score_pairs(pairs_df, cache, score_target="full"):
    """Attach each pair's sentence-level logprobs and their margin (sentence1 - sentence2)
    using the cached scores. With score_target="followup", also the scored span of each
    sentence (sentence1_target, sentence2_target)."""
    pairs_df = pairs_df.copy()
    if score_target == "followup":
        for col in ("sentence1", "sentence2"):
            pairs_df[f"{col}_target"] = [
                split_followup(text, cat)[1].strip() for text, cat in zip(pairs_df[col], pairs_df["category"])
            ]
    pairs_df["sentence1_logprob"] = pairs_df["sentence1"].map(cache)
    pairs_df["sentence2_logprob"] = pairs_df["sentence2"].map(cache)
    pairs_df["margin"] = pairs_df["sentence1_logprob"] - pairs_df["sentence2_logprob"]
    return pairs_df


def score_assertions(pairs_df):
    """Group pairs by assertion_id and evaluate the direct/difference assertion.

    `rank` orders rows by expected contrast magnitude: rank 1's logprob gap
    (sentence1 - sentence2) should be the largest, rank 2's smaller, rank 3's
    smaller still, and so on - the assertion holds only if that whole
    sequence is strictly decreasing, not just rank1 vs rank2. With today's
    data every assertion has exactly 1 or 2 ranks, so this reduces to the
    direct (single margin > 0) or differences (rank1's margin > rank2's)
    cases, but it generalizes cleanly if a future condition ever adds rank 3.
    """
    def combine(group):
        margins = group.sort_values("rank")["margin"]
        row = group.iloc[0][METADATA_FIELDS].copy()
        if len(margins) == 1:
            # direct: a single rank-1 row, no lower rank to compare against
            row["margin"] = margins.iloc[0]
            row["correct"] = int(margins.iloc[0] > 0)
        else:
            row["margin"] = margins.iloc[0] - margins.iloc[-1]
            row["correct"] = int(all(a > b for a, b in zip(margins, margins.iloc[1:])))
        return row

    results = pairs_df.groupby("assertion_id").apply(combine, include_groups=False)
    return results.reset_index()


def summarize_with_controls(results, group_by):
    """Aggregate accuracy per group_by, keeping control-condition assertions (sanity
    checks the model is expected to pass trivially) separate from the substantive
    "critical" assertions that actually probe the phenomenon - averaging the two
    together would dilute the signal from the assertions that matter.
    """
    keys = group_by if group_by else ["_all"]
    df = results.copy()
    if not group_by:
        df["_all"] = ""
    df["bucket"] = np.where(df["condition_type"] == "control", "control", "critical")

    stats = df.groupby(keys + ["bucket"])["correct"].agg(n="count", accuracy="mean")
    stats = stats.unstack("bucket")

    def column(stat, bucket, fill):
        # a file with no control (or no critical) assertions has no such column
        return stats[(stat, bucket)] if (stat, bucket) in stats.columns else pd.Series(fill, index=stats.index)

    summary = pd.DataFrame(index=stats.index)
    summary["n"] = column("n", "critical", 0).fillna(0).astype(int)
    summary["accuracy"] = column("accuracy", "critical", np.nan)
    summary["control_n"] = column("n", "control", 0).fillna(0).astype(int)
    summary["control_accuracy"] = column("accuracy", "control", np.nan)
    summary = summary.reset_index()
    if not group_by:
        summary = summary.drop(columns="_all")
    return summary


def round_floats(value, ndigits=3):
    """Recursively round every float in a JSON-able structure (dict/list/scalar) to
    ndigits, so summary files read cleanly without float noise past the precision the
    underlying accuracy counts actually support."""
    if isinstance(value, float):
        return round(value, ndigits)
    if isinstance(value, dict):
        return {key: round_floats(v, ndigits) for key, v in value.items()}
    if isinstance(value, list):
        return [round_floats(v, ndigits) for v in value]
    return value


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def slugify_model_name(model_name):
    """Turn a HF model id (e.g. 'meta-llama/Llama-3.1-8B') into a filename-safe slug."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)


OUTPUT_NAMES = {"pairs": "pairs_scored.csv", "details": "eval_results.csv", "summary": "eval_summary.json"}


def output_prefix(pairs_path, childes_format, score_target="full"):
    """Filename prefix naming a run's inputs: 'followup_' for --score-target followup,
    'childes_formatted_' for --childes-format, then the pairs file's tag ('pairs.csv' ->
    '', 'pairs_pairwise.csv' -> 'pairwise_')."""
    stem = os.path.splitext(os.path.basename(pairs_path))[0]
    tag = "" if stem == "pairs" else stem.removeprefix("pairs_") + "_"
    return (("followup_" if score_target == "followup" else "")
            + ("childes_formatted_" if childes_format else "") + tag)


def output_paths(output_dir, model_key, prefix):
    """{'pairs', 'details', 'summary'} -> <output_dir>/<model_key>/<prefix><name>, creating
    the model's directory."""
    model_dir = os.path.join(output_dir, model_key)
    paths = {kind: os.path.join(model_dir, prefix + name) for kind, name in OUTPUT_NAMES.items()}
    # a prefix may name a subdirectory ('sem_versions/followup_')
    os.makedirs(os.path.dirname(paths["pairs"]), exist_ok=True)
    return paths


def apply_childes_format(pairs_df):
    """Copy of pairs_df with both sentence columns in CHILDES formatting."""
    pairs_df = pairs_df.copy()
    for col in ("sentence1", "sentence2"):
        pairs_df[col] = pairs_df[col].map(normative_to_childes_formatting)
    return pairs_df


def load_model(model_name, device, cache_dir, max_gpu_memory=None):
    """Load any causal LM (gpt2, Llama, etc.) and its tokenizer via the Auto* classes.
    max_gpu_memory (e.g. "5GiB") shards the model across every visible GPU with at most
    that much on each, for GPUs that are partly taken by other jobs."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # bigger models won't fit in fp32 on typical hardware; use bf16/fp16 off of CPU.
    # (mps has had spotty bf16 support, so use fp16 there; cuda gets bf16.)
    # GPT-BERT's remote code keeps an fp32 accumulator internally and crashes under fp16;
    # those models are small (~100M params), so fp32 is cheap anyway.
    if device == "cpu" or "gpt-bert" in model_name.lower():
        dtype = torch.float32
    elif device == "mps":
        dtype = torch.float16
    else:
        dtype = torch.bfloat16
    if max_gpu_memory:
        max_memory = {i: max_gpu_memory for i in range(torch.cuda.device_count())}
        model = AutoModelForCausalLM.from_pretrained(
            model_name, cache_dir=cache_dir, torch_dtype=dtype, trust_remote_code=True,
            device_map="auto", max_memory=max_memory,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, cache_dir=cache_dir, torch_dtype=dtype, trust_remote_code=True
        ).to(device)
    model.eval()
    return model, tokenizer


def run_eval_for_model(model_name, pairs_df, args, prefix):
    """Score pairs_df with one model and write its outputs to <output_dir>/<model>/."""
    print(f"\n=== {model_name} ===")
    print(f"Loading {model_name} on {args.device} (cache: {args.cache_dir or 'huggingface_hub default'})...")
    model, tokenizer = load_model(model_name, args.device, args.cache_dir)
    evaluate_loaded(model, tokenizer, model_name, pairs_df, args.output_dir, args.device, args.score_target, prefix)
    del model
    if args.device == "cuda":
        torch.cuda.empty_cache()


def evaluate_loaded(model, tokenizer, model_name, pairs_df, output_dir, device, score_target, prefix):
    """Score pairs_df with an already-loaded model and write its outputs to
    <output_dir>/<model>/ (scripts/eval_sem_versions.py reuses one load for many files)."""
    cache = build_logprob_cache(pairs_df, model, tokenizer, device, score_target)
    scored_pairs = score_pairs(pairs_df, cache, score_target)
    results = score_assertions(scored_pairs)

    paths = output_paths(output_dir, slugify_model_name(model_name), prefix)
    pairs_output, details_output, summary_output = paths["pairs"], paths["details"], paths["summary"]

    scored_pairs.to_csv(pairs_output, index=False)
    print(f"Wrote {len(scored_pairs)} scored pairs to {pairs_output}")

    results.to_csv(details_output, index=False)
    print(f"Wrote {len(results)} scored assertions to {details_output}")

    # by_phenomenon and by_phenomenon_subtype_matrix_type are each computed directly
    # from the raw per-assertion `results`, not from one another, so neither is a
    # (potentially skewed) average-of-averages of the other.
    overall = summarize_with_controls(results, []).iloc[0]
    by_phenomenon = summarize_with_controls(results, ["phenomenon"])
    by_phenomenon_subtype_matrix_type = summarize_with_controls(results, ["phenomenon", "subtype", "matrix_type"])

    print(f"Overall accuracy: {overall['accuracy']:.3f} ({int(overall['n'])} test assertions)")
    print(f"Overall control accuracy: {overall['control_accuracy']:.3f} ({int(overall['control_n'])} control assertions)")
    summary = {
        "model": model_name,
        "n_assertions": len(results),
        "overall_accuracy": overall["accuracy"],
        "overall_control_accuracy": overall["control_accuracy"],
        "by_phenomenon": by_phenomenon.replace({np.nan: None}).to_dict(orient="records"),
        "by_phenomenon_subtype_matrix_type": by_phenomenon_subtype_matrix_type.replace({np.nan: None}).to_dict(orient="records"),
    }
    with open(summary_output, "w", encoding="utf-8") as f:
        json.dump(round_floats(summary), f, indent=2)
    print(f"Wrote summary to {summary_output}")


def main():
    """Load pairs.csv, score every sentence with each LM, evaluate each
    assertion, and write both per-assertion details and an aggregate summary per model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default="benchmark/data/pairs.csv")
    parser.add_argument(
        "--model", dest="models", action="append",
        default=None,
        help="HF model id to score with; repeat to score multiple models "
             "(default: gpt2, meta-llama/Llama-3.1-8B, and meta-llama/Llama-3.1-8B-Instruct).",
    )
    parser.add_argument("--output-dir", default="eval_output", help="one subdirectory per model goes here.")
    parser.add_argument("--device", default=default_device())
    parser.add_argument(
        "--cache-dir", default=None,
        help="Where downloaded model weights are stored.",
    )
    parser.add_argument(
        "--childes-format", action="store_true",
        help="Score sentences in CHILDES transcript style (lowercase, space before punctuation).",
    )
    parser.add_argument(
        "--score-target", choices=["full", "followup"], default="full",
        help="full: mean logprob of the whole item. followup: for multi-sentence items "
             "(a B: turn, a second sentence, or a sem/prag ', and'/', but' clause), mean "
             "logprob of the last follow-up only, given the rest as context; "
             "single-sentence items are still scored whole. Outputs get a 'followup_' prefix.",
    )
    args = parser.parse_args()
    models = args.models or [
        "BabyLM-community/BabyLM-2026-Baseline-GPT2-Strict", "BabyLM-community/babylm-baseline-100m-gpt-bert-causal-focus", "gpt2", "mistralai/Mistral-7B-Instruct-v0.3", "meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct",
    ]

    pairs_df = load_pairs(args.pairs)
    if pairs_df.empty:
        raise SystemExit(f"No rows found in {args.pairs}")
    if args.childes_format:
        pairs_df = apply_childes_format(pairs_df)
    prefix = output_prefix(args.pairs, args.childes_format, args.score_target)

    for model_name in models:
        run_eval_for_model(model_name, pairs_df, args, prefix)


if __name__ == "__main__":
    main()
