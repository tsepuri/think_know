# Alternative rules, not in use

Rules considered and set aside, kept so they can be swapped back into the coders' guidelines
(`scripts/qwen_guidelines.md`, the v2 app's `public/index.html`) and Qwen's clarifications
(`cache/qwen/hillclimb/candidates/`). Each entry says what it replaces.

## *You know* + a clause with no complementizer

**In use (2026-12-13): clause-initial, as a default.** *you know* directly followed by a complete clause with no
*that*, wh-word, *if* or *whether* is a Parenthetical commenting on that clause, wherever it comes (*you know
Grandma's coming tomorrow*, *but you know it's fine*), by default even when the listener might already know
it. It's not a hard rule: when the surrounding turns make clear that the speaker is pointing to what the
listener knows (reminding them of something they saw, were told or just said), it's a Declarative complement.
The default was chosen because it can be applied reliably; the override keeps clear appeals to shared
knowledge Declarative. In context, the example that prompted the choice (135000133867, MOT to a 2;3 child
in pretend play: *you know mama likes ketchup and mustard on her hotdogs*) reads as Parenthetical too. In the
corpus the default moves about 3,900 *know* declaratives to parenthetical (a word-pattern estimate, before
any overrides), raising *know*'s interrogative share of clausal tokens from about 0.70 to 0.75. The first
version (prompt candidate c06, 2026-12-13) had no override.

**Alternative 1: after a conjunction only.** Parenthetical only when *you know* follows *and*, *but*, *so*
or *because* and breaks into a clause the speaker has started (*yeah but you know it's okay*, *and you know
I sort of resented it*). At the start of an utterance, *you know* + clause stays a Declarative complement
(*you know Grandma's coming tomorrow*). About 540 *know* declaratives move; the
interrogative share goes from about 0.698 to 0.704. Prompt text:

> - ***You know* before a whole clause.** *you know* at the start of the utterance, followed by a complete
>   clause it introduces, takes that clause as a **Declarative** complement, with matrix **Declarative**
>   (*you know Grandma's coming tomorrow*). After *and*, *but*, *so* or *because*, where it breaks into a
>   clause the speaker has started (*but you know it's fine*, *and you know I didn't mind*), it is a
>   **Parenthetical** commenting on that clause, embedded **Declarative**.

**Alternative 2: by meaning.** Declarative when *you know* appeals to something the listener knows or should
know (*that* could be added without changing the meaning: *you know Daddy's coming tonight*); Parenthetical when it's a filler or softener before new information, a reassurance or
the speaker's own view (*yeah but you know it's okay*, *you know I've never been to the circus*). Closest
to how the clear cases read, but a judgment call that coders split on (*you know mama likes ketchup and mustard on her
hotdogs* was read both ways before its context settled it), and the corpus shift can't be estimated without labelling. Prompt text:

> - ***You know* before a whole clause.** *you know* followed by a complete clause is a **Declarative**
>   complement (matrix **Declarative**) when the speaker appeals to something the listener knows or should
>   know, so that *that* could be added without changing the meaning (*you know Grandma always brings
>   cake*). It is a **Parenthetical** (embedded **Declarative**) when it is a filler or softener before new
>   information, a reassurance or the speaker's own view (*but you know it's fine*, *you know I've never
>   seen a whale*).

**Before 2026-12-13 (prompt candidates up to c05):** a clause-initial *you know* + clause was a Declarative
complement unless set off by a pause or filler, and *you know* + a *when*/*if* clause leading into a main
clause was a Declarative complement too (*you know when you sneeze you say bless you*). The *when*/*if* case
became Parenthetical first (c05, from *you know when Nana comes maybe we could bake that for her*).

## Qwen's prompt: the final version and two alternatives (hill climb, 2026-12-14)

All in thinking mode (`QWEN_THINKING=1`) with an 11,000-token reasoning budget (`QWEN_MAX_LEN=16384`,
`QWEN_THINK_TOKENS=11000`; the 5,000-token budget cut off about 7% of items, this one about 2–4%). Prompt = the
coders' guidelines (`scripts/qwen_guidelines.md`) + the candidate's clarifications
(`cache/qwen/hillclimb/candidates/`). Accuracy against the coders on declarative / interrogative / other, each item
counted once; dev (228 items) chose, test (223) checks. Noise between runs of one prompt is about ±2 points.

| version | *you know* + clause | added clarifications | dev | test | dev + test | test controversial |
|---|---|---|---|---|---|---|
| **final: c11_d_all** | soft (Parenthetical by default) | false starts, restarts, conditionals with a question main clause, quoted thoughts | **0.908** | 0.917 | **0.912** | 0.800 |
| alternative 1: c09_falsestart | soft | false starts | 0.879 | 0.937 | 0.908 | 0.860 |
| alternative 2: c10_hard_falsestart | hard (always Parenthetical) | false starts | 0.884 | 0.924 | 0.904 | 0.820 |
| before (c07, 5,000-token thinking) | soft | — | 0.895 | 0.892 | 0.894 | 0.793 |

Also run: c07 / c06 (soft / hard, no false starts) at the 11,000 budget: dev 0.886 / 0.890, test 0.897 / 0.886;
c11_a (+restarts) 0.890 / 0.919, c11_b (+conditionals) 0.897 / 0.917, c11_c (+quoted thoughts) 0.893 / 0.917.

- **Final, c11_d_all.** Best on dev, the pre-registered choice. Its test score is below alternative 1's, but the
  gap (4.5 items) is within noise, and part of alternative 1's test gain is not clean: the false-start rule was
  written after reading a list of errors that included 8 test items (3 of the 9 test points it gained came from
  those). Labels for all 820 annotation items: `cache/qwen/final/c11_d_all_thinking16k.jsonl`.
- **Alternative 1, c09_falsestart.** The fewest added rules: just the false-start guideline. Choose it if the extra
  clarifications (restarts, conditionals, quoted thoughts) aren't adopted in the coders' guidelines, since then they
  would teach Qwen rules the coders don't follow. Note its restart sentence contradicts the coders' older restart
  rule (*label what it takes before the restart*); c11_a/c11_d settle that.
- **Alternative 2, c10_hard_falsestart.** The hard *you know* rule (no override by context). Simpler to apply and
  about as accurate; choose it if the coders adopt the hard rule.

Shared dev errors that no prompt fixed (26 items wrong in all three 11,000-budget round-one runs): 7 are *you know*
+ clause items coded under the old rule (would move with a recode under the new one), 2 are v1 *you know what*
items (v1 had no "You know what" category), and most of the rest are items the coders split on.

**Coders' guidelines.** The false-start rule (with the restart exception from c11_a) replaced the old restart
sentence in the v2 app (`annotation/public/index_v2.html`, local only, not deployed; backup in
`annotation/backup-2026-12-14/`). `scripts/qwen_guidelines.md` is left as it was so the prompt the labels came from
stays reproducible: the false-start and restart text lives in the c11_d_all candidate. The conditional and
quoted-thought clarifications are Qwen-only so far.

**With the final labels in the notebook** (`notebooks/childes_parsers.py`, majority with the Qwen fallback, all
454 judged items, which include the dev items the prompt was tuned on): accuracy 0.916 (κ 0.87), controversial
0.815, very controversial 0.787. On the double-coded items, agreement with a held-out coder matches coder–coder
agreement: 0.885 vs 0.889 overall and 0.820 vs 0.820 on controversial items, with paired differences of −0.004
[−0.045, +0.032] and 0.000 [−0.068, +0.060].
