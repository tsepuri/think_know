"""Hill-climb the clarifications in Qwen's prompt (scripts/qwen_label.py) against the coders.

The prompt is the coders' guidelines plus a block of clarifications; a candidate is a different
clarification block. Candidates are scored on the clausal decision (declarative / interrogative /
other: what the majority pipeline votes on) over a dev half of the judged annotation items, and the
best one is checked once on the held-out test half.

    python scripts/qwen_hillclimb.py items          # local: judged items + dev/test split -> cache/qwen/hillclimb/
    rsync -a cache/qwen/hillclimb/ scripts/qwen_label.py scripts/qwen_hillclimb.py ... node14  (see annotation/README.md)
    python scripts/qwen_hillclimb.py worker DIR     # node14: loads the model once, labels each new candidate
    python scripts/qwen_hillclimb.py labels         # local: rescore on the latest coder labels, same dev/test split
    python scripts/qwen_hillclimb.py score          # local: dev (and test) scores of every candidate, each item once

The worker waits for candidates in DIR/candidates/<name>.md (the clarification block, markdown) and
writes DIR/out/<name>.jsonl; a name starting with `test__` labels the test half as well. It exits
after an hour with nothing to do, or when DIR/STOP exists.
"""

import argparse
import json
import pathlib
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
HILL = ROOT / "cache" / "qwen" / "hillclimb"


def build_items(seed=0):
    from types import SimpleNamespace

    import pandas as pd

    sys.path.insert(0, str(ROOT))
    from scripts import annotation_agreement as aa
    from scripts import childes as ch

    res = ROOT / "annotation" / "results"
    v1 = aa.load_labels(SimpleNamespace(csv=sorted(res.glob("annotations_*.csv"))[-1])).assign(set="v1")
    v2 = aa.v2_labels(sorted(res.glob("v2_*/annotations.jsonl"))[-1]).assign(set="v2")
    labels = pd.concat([v1, v2], ignore_index=True)
    labels = labels[labels.human != "unclear"]
    clausal = lambda s: s.where(s.isin(ch.CLAUSAL), "other")
    labels = labels.assign(clausal=clausal(labels.human))[["item", "annotator", "set", "human", "clausal"]]

    # how controversial each item's token is, from the current pipeline
    key = pd.read_csv(ROOT / "annotation" / "data" / "items_key.csv")
    key = key.assign(source=key.get("source", "random").fillna("random"))[["item", "id", "lemma", "k", "source"]]
    cache = ROOT / "cache"
    utterances, tokens = ch.load_utterances(cache), ch.load_target_tokens(cache)
    gra = ch.classify_gra_utterances(tokens, utterances)
    cait = ch.classify_cait(pd.read_parquet(cache / "childes_mental_verb_cait.parquet"), utterances, variants=ch.variant_targets(gra))
    tk = ch.majority_verbs(gra, cait, ch.load_qwen_labels(cache))
    key = key.merge(tk[["id", "lemma", "k", "category_gra", "category_cait", "vote"]], on=["id", "lemma", "k"], how="left")
    key["controversial"] = clausal(key.category_gra.fillna("")) != clausal(key.category_cait.fillna(""))
    key["very"] = key.vote.eq("CAIT fallback")
    key = key[key.item.isin(labels.item)]

    # dev/test halves, by item, stratified by verb, how the item was picked, and controversy
    strata = key.lemma + "|" + key.source + "|" + key.controversial.astype(str) + "|" + key.very.astype(str)
    order = key.assign(_s=strata).sample(frac=1, random_state=seed)
    order["split"] = ["dev" if i % 2 == 0 else "test" for i in order.groupby("_s").cumcount()]
    key = key.merge(order[["item", "split"]], on="item")

    items = {it["item"]: it for it in json.loads((ROOT / "annotation" / "data" / "items.json").read_text())}
    HILL.mkdir(parents=True, exist_ok=True)
    with (HILL / "items.jsonl").open("w") as f:
        for row in key.itertuples():
            f.write(json.dumps({**items[row.item], "split": row.split}) + "\n")
    key.drop(columns=["id", "k"]).to_csv(HILL / "split.csv", index=False)
    labels.to_csv(HILL / "labels.csv", index=False)
    print(f"{len(key)} items ({(key.split == 'dev').sum()} dev), {len(labels)} judgments -> {HILL}")
    print(key.groupby(["split", "controversial", "very"]).size().unstack("split").to_string())


def refresh_labels():
    """Rebuild labels.csv from the latest v1 and v2 exports for the items already in split.csv, keeping the
    dev/test split (and Claude's extra labels) as they are, so later candidates are scored on every coder's
    judgment so far (e.g. the double-coded items) without moving items between the halves."""
    from types import SimpleNamespace

    import pandas as pd

    sys.path.insert(0, str(ROOT))
    from scripts import annotation_agreement as aa
    from scripts import childes as ch

    res = ROOT / "annotation" / "results"
    v1 = aa.load_labels(SimpleNamespace(csv=sorted(res.glob("annotations_*.csv"))[-1])).assign(set="v1")
    v2 = aa.v2_labels(sorted(res.glob("v2_*/annotations.jsonl"))[-1]).assign(set="v2")
    labels = pd.concat([v1, v2], ignore_index=True)
    labels = labels[(labels.human != "unclear") & labels.item.isin(pd.read_csv(HILL / "split.csv").item)]
    labels = labels.assign(clausal=labels.human.where(labels.human.isin(ch.CLAUSAL), "other"))[["item", "annotator", "set", "human", "clausal"]]
    old = pd.read_csv(HILL / "labels.csv")
    pd.concat([labels, old[old.set == "claude"]], ignore_index=True).to_csv(HILL / "labels.csv", index=False)
    print(f"{len(labels)} coder judgments of {labels.item.nunique()} items (was {(old.set != 'claude').sum()})")


def add_extra(seed=0):
    """Add the extra corpus items labelled by Claude (extra_items.jsonl, extra_labels.csv: inverted
    questions after the verb, which the coders' items barely cover) as their own set, split in half
    by kind, speaker group and cues. They are scored apart from the coders' judgments."""
    import pandas as pd

    sys.path.insert(0, str(ROOT))
    from scripts import annotation_agreement as aa
    from scripts import childes as ch

    extra = pd.read_csv(HILL / "extra_labels.csv")
    extra = extra.sample(frac=1, random_state=seed)
    extra["split"] = ["dev" if i % 2 == 0 else "test" for i in extra.groupby(["kind", "speaker_group", "cues"]).cumcount()]
    items = {json.loads(l)["item"]: json.loads(l) for l in (HILL / "extra_items.jsonl").read_text().splitlines() if l.strip()}
    base = [json.loads(l) for l in (HILL / "items.jsonl").read_text().splitlines() if l.strip() and not json.loads(l)["item"].startswith("x-")]
    with (HILL / "items.jsonl").open("w") as f:
        for it in base + [{**items[r.item], "split": r.split} for r in extra.itertuples()]:
            f.write(json.dumps(it) + "\n")
    human = aa.v2_category(extra)
    labels = pd.read_csv(HILL / "labels.csv")
    labels = pd.concat([labels[labels.set != "claude"], pd.DataFrame({
        "item": extra.item, "annotator": "claude", "set": "claude", "human": human,
        "clausal": human.where(human.isin(ch.CLAUSAL), "other")})], ignore_index=True)
    labels.to_csv(HILL / "labels.csv", index=False)
    split = pd.read_csv(HILL / "split.csv")
    split = pd.concat([split[~split.item.str.startswith("x-")], extra.assign(
        source="claude:" + extra.kind, controversial=False, very=False, lemma=extra.item.str.split(":").str[1])[
        ["item", "lemma", "source", "controversial", "very", "split"]]], ignore_index=True)
    split.to_csv(HILL / "split.csv", index=False)
    print(f"{len(extra)} extra items ({(extra.split == 'dev').sum()} dev)")


def worker(directory, idle_hours=1.0):
    import os

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import qwen_label as ql

    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    (directory / "out").mkdir(exist_ok=True)
    # QWEN_THINKING=1: Qwen reasons first (enable_thinking), sampled as Qwen recommends for thinking mode, and the JSON
    # answer is read from the text after </think> (no constrained decoding, which would also constrain the reasoning)
    thinking = os.environ.get("QWEN_THINKING") == "1"
    # QWEN_MAX_LEN / QWEN_THINK_TOKENS raise the context and the reasoning budget. A length other than 8192 failed at
    # start-up ('NoneType' has no attribute 'size' in the profile run) when it reused the compile cache built for
    # 8192 (the ahead-of-time compile in ~/.cache/vllm/torch_compile_cache/torch_aot_compile isn't keyed on the
    # length, and a separate compilation cache_dir doesn't move it), so other lengths skip the compile cache.
    max_len = int(os.environ.get("QWEN_MAX_LEN", "8192"))
    think_tokens = int(os.environ.get("QWEN_THINK_TOKENS", "5000"))
    if max_len != 8192:
        os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"
        os.environ["VLLM_USE_AOT_COMPILE"] = "0"
    llm = LLM(ql.MODEL, tensor_parallel_size=len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")), max_model_len=max_len,
              max_num_seqs=32, limit_mm_per_prompt={"image": 0, "video": 0}, seed=0,
              gpu_memory_utilization=float(os.environ.get("VLLM_GPU_UTIL", "0.85")),
              quantization=os.environ.get("VLLM_QUANTIZATION") or None)  # e.g. fp8, to fit on one GPU
    params = (SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=think_tokens, seed=0) if thinking
              else SamplingParams(temperature=0, max_tokens=300, structured_outputs=StructuredOutputsParams(json=ql.SCHEMA)))
    last = time.time()
    while not (directory / "STOP").exists() and time.time() - last < idle_hours * 3600:
        todo = [p for p in sorted((directory / "candidates").glob("*.md")) if not (directory / "out" / f"{p.stem}.jsonl").exists()]
        if not todo:
            time.sleep(20)
            continue
        path, t0 = todo[0], time.time()
        items = [json.loads(l) for l in (directory / "items.jsonl").read_text().splitlines() if l.strip()]  # reread: items can be added
        system = ql.system_prompt(path.read_text())
        batch = [it for it in items if it["split"] == "dev" or path.stem.startswith("test__")]
        convs = [[{"role": "system", "content": system}, {"role": "user", "content": ql.user_prompt(it)}] for it in batch]
        outs = llm.chat(convs, params, chat_template_kwargs={"enable_thinking": thinking}, use_tqdm=False)
        rows = []
        for it, o in zip(batch, outs):
            text = o.outputs[0].text
            extra = {}
            if thinking:
                think, _, text = text.rpartition("</think>")
                found = re.findall(r"\{[^{}]*\}", text, flags=re.S)
                text = found[-1] if found else text
                extra = {"thinking_chars": len(think), "finished": o.outputs[0].finish_reason}
            try:
                answer = json.loads(text)
                answer = {k: answer.get(k) for k in ("reason", "matrix", "embedded")}
                answer = {**answer, **{k: None for k in ("matrix", "embedded") if answer[k] not in (ql.MATRIX if k == "matrix" else ql.EMBEDDED)}}
            except (json.JSONDecodeError, AttributeError):
                answer = {"reason": text[-400:], "matrix": None, "embedded": None}
            rows.append(json.dumps({"item": it["item"], "split": it["split"], **answer, **extra}))
        tmp = directory / "out" / f"{path.stem}.jsonl.tmp"
        tmp.write_text("\n".join(rows) + "\n")
        tmp.rename(directory / "out" / f"{path.stem}.jsonl")
        print(f"{path.stem}: {len(batch)} items ({time.time() - t0:.0f}s)", flush=True)
        last = time.time()


def score(show_errors=None):
    import pandas as pd

    sys.path.insert(0, str(ROOT))
    from scripts import annotation_agreement as aa
    from scripts import childes as ch

    split, labels = pd.read_csv(HILL / "split.csv"), pd.read_csv(HILL / "labels.csv")
    clausal = lambda s: s.where(s.isin(ch.CLAUSAL), "other")
    rows = []
    for path in sorted((HILL / "out").glob("*.jsonl")):
        out = pd.read_json(path, lines=True)
        out = out.assign(qwen=clausal(aa.v2_category(out.fillna("unclear"))))
        j = labels.merge(out[["item", "qwen", "reason", "matrix", "embedded"]], on="item").merge(split, on="item")
        j["right"] = j.qwen == j.clausal
        # each item counts once: the share of its coders Qwen matches (0.5 on a double-coded item the coders disagree on)
        im = lambda d: d.groupby("item").right.mean().mean()
        for sp, d_all in j.groupby("split"):
            d, x = d_all[d_all.set != "claude"], d_all[d_all.set == "claude"]  # coders' judgments; Claude's extra items
            n = d.item.nunique()
            c = d[d.controversial]
            rows.append({"candidate": path.stem, "split": sp, "items": n, "accuracy": im(d), "right": im(d) * n,
                         "non-controversial": im(d[~d.controversial]), "controversial": im(c),
                         "very controversial": im(d[d.very]), "n controversial": c.item.nunique(),
                         "extra (Claude)": x.right.mean() if len(x) else None, "n extra": len(x),
                         "extra wh": x[x.source == "claude:wh inverted"].right.mean() if len(x) else None,
                         "extra yes/no": x[x.source == "claude:yes/no inverted"].right.mean() if len(x) else None})
        if show_errors == path.stem:
            err = j[(j.split == "dev") & ~j.right].merge(pd.read_csv(ROOT / "annotation" / "data" / "items_key.csv")[["item", "gloss"]], on="item")
            pd.set_option("display.width", 250, "display.max_colwidth", 140, "display.max_rows", 400)
            print(err[["item", "gloss", "human", "clausal", "matrix", "embedded", "qwen", "reason"]].to_string())
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("items")
    sub.add_parser("extra")
    sub.add_parser("labels")
    w = sub.add_parser("worker")
    w.add_argument("directory", type=pathlib.Path)
    s = sub.add_parser("score")
    s.add_argument("--errors", help="print this candidate's dev errors")
    args = parser.parse_args()
    if args.cmd == "items":
        build_items()
    elif args.cmd == "extra":
        add_extra()
    elif args.cmd == "labels":
        refresh_labels()
    elif args.cmd == "worker":
        worker(args.directory)
    else:
        score(args.errors)


if __name__ == "__main__":
    main()
