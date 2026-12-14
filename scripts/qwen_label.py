"""Label think/know tokens with an LLM under the v2 annotation scheme (matrix type + embedded
clause), given the coders' guidelines (scripts/qwen_guidelines.md) and the same context the coders
see. Items come from scripts/qwen_items.py. Greedy decoding, the answer constrained to JSON with a
short reason first and then the two labels. Resumes from an existing output file.

    CUDA_VISIBLE_DEVICES=2,7 python scripts/qwen_label.py cache/qwen/annotation.jsonl --out cache/qwen/out/annotation.jsonl

Runs on node14-ccn2cluster in /data/tsepuri/miniconda3/envs/vllm-cu12 (vLLM 0.32).
"""

import argparse
import json
import os
import pathlib
import time

HERE = pathlib.Path(__file__).resolve().parent
MODEL = "/data2/thekej/hf_cache/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
MATRIX = {"declarative": "Declarative", "polar_question": "Polar question", "matrix_wh_question": "Matrix wh-question", "imperative": "Imperative",
          "parenthetical": "Parenthetical", "you_know_what": "“You know what”", "unclear": "Unclear"}
EMBEDDED = {"none": "None", "declarative": "Declarative", "interrogative": "Interrogative", "so": "“So”", "infinitival": "Infinitive",
            "NP": "Noun phrase", "PP": "Prepositional phrase", "unclear": "Unclear"}
# the annotation site's end marks for CHILDES utterance types
END = {"question": "?", "declarative": ".", "imperative_emphatic": "!", "trail off": "…", "trail off question": "…?", "interruption": " +/",
       "interruption question": " +/?", "self interruption": " +//", "self interruption question": " +//?"}
# Clarifications for the model only, where its labels went against the coders' (scripts/qwen_agreement.py).
# Examples are made up, not taken from annotated items.
CLARIFICATIONS = """
## Clarifications

- **You know + wh-clause.** *you know* followed directly by a wh-clause takes that clause as its complement, even
  when it brings up a topic in passing or the speaker carries on afterwards (*you know how we went to the zoo
  yesterday*, *you know where Grandma keeps the cookies*, *you know how I always do that*, *you know exactly
  where it goes*, *you know what a hammer is*). Label it matrix **Declarative** (or **Polar question** if it is
  asked), embedded **Interrogative**. It is not a **Parenthetical**: that needs *you know* set off from a clause
  that does not depend on it (*it's you know big*, *you know, he's nice*, *he's nice you know*). It is not
  **“You know what”** either: that needs the bare wh-word on its own, followed by something new
  (*you know what? I saw a dog*), not a wh-clause with its own subject and verb (*you know what that is*).
"""
SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string", "maxLength": 400}, "matrix": {"enum": list(MATRIX)}, "embedded": {"enum": list(EMBEDDED)}},
    "required": ["reason", "matrix", "embedded"], "additionalProperties": False,
}


def system_prompt(clarifications=CLARIFICATIONS):
    labels = lambda d: "\n".join(f"- `{k}`: {v}" for k, v in d.items())
    return (
        "You are a careful linguistic annotator labelling uses of the verbs *think* and *know* in transcribed speech between "
        "children and adults (CHILDES). You follow these guidelines, written for the human annotators:\n\n"
        + (HERE / "qwen_guidelines.md").read_text()
        + clarifications
        + "\nAnswer with JSON: `reason`, one or two sentences on what the highlighted verb takes; then `matrix`, one of\n"
        + labels(MATRIX) + "\nand `embedded`, one of\n" + labels(EMBEDDED)
    )


def user_prompt(item):
    line = lambda speaker, text: f"{speaker or '?'}: {text}"
    gloss = lambda t: (t["gloss"] + END.get(t["type"], "")) if t.get("gloss") else "(no words transcribed)"
    words = " ".join(f"[[{w}]]" if i == item["target"] else w for i, w in enumerate(item["words"])) + END.get(item["type"], "")
    before = [line(t["speaker"], gloss(t)) for t in item["context"] if t["offset"] < 0]
    after = [line(t["speaker"], gloss(t)) for t in item["context"] if t["offset"] > 0]
    return ("Earlier turns:\n" + ("\n".join(before) or "(none)")
            + f"\n\nTarget utterance (the highlighted verb is in [[double brackets]]):\n>> {line(item['speaker'], words)}"
            + "\n\nLater turns:\n" + ("\n".join(after) or "(none)")
            + f"\n\nLabel the highlighted *{item['lemma']}*.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--print-prompt", action="store_true", help="print the first prompt and exit")
    args = parser.parse_args()

    items = [json.loads(l) for l in args.items.read_text().splitlines() if l.strip()][: args.limit]
    system = system_prompt()
    if args.print_prompt:
        print(system, "\n\n-----\n", user_prompt(items[0]))
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["item"] for l in args.out.read_text().splitlines() if l.strip()} if args.out.exists() else set()
    todo = [it for it in items if it["item"] not in done]
    print(f"{len(items)} items, {len(done)} done, {len(todo)} to label", flush=True)
    if not todo:
        return

    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"  # FlashInfer's sampler JIT needs a newer nvcc than ccn2 has
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    llm = LLM(args.model, tensor_parallel_size=len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")), max_model_len=8192,
              max_num_seqs=32, limit_mm_per_prompt={"image": 0, "video": 0}, seed=0,
              gpu_memory_utilization=float(os.environ.get("VLLM_GPU_UTIL", "0.85")))
    params = SamplingParams(temperature=0, max_tokens=300, structured_outputs=StructuredOutputsParams(json=SCHEMA))
    with args.out.open("a") as f:
        for start in range(0, len(todo), args.batch):
            batch, t0 = todo[start: start + args.batch], time.time()
            convs = [[{"role": "system", "content": system}, {"role": "user", "content": user_prompt(it)}] for it in batch]
            outs = llm.chat(convs, params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
            for it, o in zip(batch, outs):
                text = o.outputs[0].text
                try:
                    answer = json.loads(text)
                except json.JSONDecodeError:
                    answer = {"reason": text, "matrix": None, "embedded": None}
                f.write(json.dumps({"item": it["item"], "lemma": it["lemma"], **answer}) + "\n")
            f.flush()
            print(f"{start + len(batch)}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
