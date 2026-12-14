"""Score the Entailment/Projection wordings (benchmark/data/sem_versions/pairs_sem_<name>.csv
and pairs_pairwise_sem_<name>.csv, from benchmark/scripts/make_sem_versions.py) with each model,
once with whole-item scoring and once scoring only the follow-up given the rest as
context (eval.py's --score-target followup), loading each model once for all files.
The main pairs.csv / pairs_pairwise.csv also get a follow-up run (their whole-item runs
come from eval.py).

    python -m scripts.eval_sem_versions --model gpt2

The wordings' outputs go in eval_output/<model>/sem_versions/ ([followup_]sem_<name>_eval_results.csv,
[followup_]pairwise_sem_<name>_eval_results.csv, ...), the main files' follow-up runs where
eval.py puts them (eval_output/<model>/followup_eval_results.csv, ...).
"""
import argparse
import glob
import os

import torch

from scripts.eval import default_device, evaluate_loaded, load_model, load_pairs, output_prefix


SUBDIR = "sem_versions"


def jobs(data_dir):
    """(pairs path, score_target, output prefix) for every run."""
    versioned = sorted(glob.glob(os.path.join(data_dir, SUBDIR, "pairs_*sem_*.csv")))
    out = [(p, t, f"{SUBDIR}/" + output_prefix(p, False, t)) for p in versioned for t in ("full", "followup")]
    out += [(p, "followup", output_prefix(p, False, "followup"))
            for p in (os.path.join(data_dir, f) for f in ("pairs.csv", "pairs_pairwise.csv"))]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", dest="models", action="append", required=True)
    parser.add_argument("--data-dir", default="benchmark/data")
    parser.add_argument("--output-dir", default="eval_output")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--max-gpu-memory", default=None,
                        help='e.g. "5GiB": shard each model across all visible GPUs with at most this much on each')
    args = parser.parse_args()

    for model_name in args.models:
        print(f"\n=== {model_name} ===")
        model, tokenizer = load_model(model_name, args.device, args.cache_dir, args.max_gpu_memory)
        for path, target, prefix in jobs(args.data_dir):
            print(f"--- {path} ({target})", flush=True)
            evaluate_loaded(model, tokenizer, model_name, load_pairs(path), args.output_dir,
                            args.device, target, prefix)
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
