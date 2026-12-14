# Checks of the post hoc fixes (2026-11-16)

These cases were judged blind by Claude subagents from transcript context. The judges never saw which group a case came from or what the parser said. Each `*.txt` holds cases, `*.out.jsonl` holds the judgments, and `cases_key.csv` / `baseline_key.csv` map each case to its utterance, verb, group and %gra label.

| Group | n | What was judged | Result |
|---|---|---|---|
| `ykw_changed` | 1000 | tokens the *you know what* rule relabels: are they the turn of phrase? | 98.3% yes with the final rule. Its demonstrative exclusion was chosen on `ykw_0`/`ykw_1` and checked on `ykw_2`/`ykw_3`. |
| `ykw_kept` | 1000 | *know what* interrogatives the rule leaves alone: are they embedded questions? | 91% yes. Most misses are inverted *do you know what?* openers, which are left alone on purpose. |
| `retrace_recovered` | 1000 | think/know tokens recovered by the retraced-word fix: full category | declarative recall/precision 0.92/0.84, interrogative 0.95/0.90 |
| `baseline` | 500 | think/know tokens from utterances with no retraced words: full category | declarative 0.93/0.90, interrogative 0.99/0.89 |

Recovered tokens are labelled about as well as clean ones. There are 4 vs 3 declarative↔interrogative confusions. Declarative precision is a little lower because hedges (*I don't know, I saw you…*) are parsed as clauses, and those are more common in disfluent speech.
