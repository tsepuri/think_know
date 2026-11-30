"""Write an ablated or relabelled copy of the Eng-NA/Eng-UK CHILDES utterances, for the notebook's
ablation planning. Categories come from classify_complement on the chosen parse (--parser gra:
%gra, the default; cait: cache/childes_mental_verb_cait.parquet), post hoc pipeline, every
speaker. Only utterances whose sole think/know token is the targeted one are changed, so no other
think/know count moves. With D, I, C = a verb's declarative, interrogative and clausal counts:

--mode remove (option 1): remove n = I_k - D_k utterances with a know + interrogative token
    (know to 50% interrogative) and n with a think + declarative token. --control removes n random
    utterances whose sole think/know token is a know token, and n whose sole one is a think token.
--mode relabel50 (options 2 and 3 in parallel, both verbs to 50%) and --mode relabel_even (the
    same number for each verb, so both meet at (I_k + I_t) / (C_k + C_t), about 29%): edit
    think + declarative complements into interrogatives and know + interrogative complements into
    declaratives. A declarative becomes interrogative by replacing its complementizer 'that' with
    'whether', or inserting 'whether' before the clause; an interrogative becomes declarative by
    replacing its first wh-word or whether/if with 'that' (what's -> that's). Interrogatives that
    stay grammatical (if/whether as complementizer, or where, when, why or how as an adverbial,
    how not followed by a degree word: I know where he went -> I know that he went) are used first,
    then the rest (I know what you did -> I know that you did, I don't know where it is -> I don't
    know that it is, which lose an argument or predicate); --any-opener instead picks know
    interrogatives at random whatever their opener. --control edits the same numbers of
    declaratives and interrogatives, chosen from both verbs at random.

    python scripts/ablate_augment_dataset.py --mode remove
    python scripts/ablate_augment_dataset.py --mode relabel50 --control

Writes cache/ablations/<mode>[_anyopener][_control]_<parser>_seed<seed>/: utterances.parquet (load_utterances'
columns; removed utterances dropped, edited glosses replaced), changed.csv (each removed or edited
utterance, with the token's lemma and category, and for edits the new category, whether the edit
is grammatical, and the old and new gloss) and summary.json (think/know counts before and after).
"""

import argparse
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import childes as ch  # noqa: E402

CACHE = ROOT / "cache"
GRAMMATICAL = frozenset({"if", "whether", "where", "when", "why"})
# 'how' + one of these is a degree or other non-clausal how (how many, how big, how come, how to)
DEGREE = frozenset({"many", "much", "big", "old", "long", "far", "often", "tall", "high", "fast", "heavy", "bad", "good", "hard",
                    "come", "to", "about", "little", "small", "nice", "fun", "cold", "hot", "hungry", "important", "lucky", "easy"})


def counts(think_know):
    """{lemma: {declarative, interrogative, total, p_interrog_of_clausal}} for think/know verb rows."""
    table = ch.category_table(think_know)
    return {lemma: {"declarative": int(row.declarative), "interrogative": int(row.interrogative), "total": int(row.total),
                    "p_interrog_of_clausal": float(row.p_interrog_of_clausal)} for lemma, row in table.iterrows()}


def load_verbs(parser, utterances, tokens):
    if parser == "gra":
        return ch.classify_gra_utterances(tokens, utterances)
    return ch.classify_cait(pd.read_parquet(CACHE / "childes_mental_verb_cait.parquet"), utterances)


def trees(parser, ids, utterances, tokens):
    """{utterance id: (nodes, {node index: 0-based gloss word position})} for the utterances `ids`."""
    out = {}
    if parser == "gra":
        rows = tokens[tokens.utterance_id.isin(ids) & ~ch.is_retraced(tokens) & ~(tokens.gloss.isin(ch.PLACEHOLDERS) & tokens.gra_index.isna())]
        for uid, g in rows.sort_values("gra_index").groupby("utterance_id"):
            out[uid] = (ch.gra_tree(g), dict(zip(g.gra_index.astype(int), g.token_order.astype(int) - 1)))
        return out
    parses = pd.read_parquet(CACHE / "childes_mental_verb_cait.parquet")
    parses = parses[parses.id.isin(ids)]
    glosses = utterances.set_index("id").gloss
    drop = ch.retraced_positions(tokens)
    form_stem = {f: stem for stem, forms in ch.TARGET_FORMS.items() for f in forms}
    for uid, words, upos, heads, rels in zip(parses.id, parses.words, parses.upos, parses.heads, parses.rels):
        lowered = [w.lower() for w in words]
        nodes = ch._gra_nodes(list(range(1, len(words) + 1)), lowered, [form_stem.get(w, w) for w in lowered], upos,
                              [r.split(":")[0] for r in rels], [int(h) for h in heads])
        positions = [p for _, p in ch.cait_words(glosses[uid], drop.get(uid, frozenset()))]
        out[uid] = (nodes, {k + 1: p for k, p in enumerate(positions)})
    return out


def target_node(nodes, lemma):
    """The utterance's one think/know verb node."""
    return next(n for n in nodes.values() if n.lemma_ == lemma and n.pos_.upper() in ("VERB", "V"))


def declarative_site(verb):
    """('replace' its complementizer that | 'insert' before the clause, node), or None."""
    clause = next((c for c in verb.children if c.dep_ == "ccomp" and c.i > verb.i and c.left_edge.i > verb.i), None)
    if clause is None:
        return None
    opener = ch._opener(clause)
    if ch._word(opener) == "that" and opener.dep_ == "mark":
        return "replace", opener
    return "insert", clause.left_edge


def interrogative_site(verb):
    """('replace', the first wh-word or whether/if right of the verb in its subtree), or None."""
    wh = next((t for t in sorted(verb.subtree, key=lambda t: t.i) if t.i > verb.i and ch._word(t) in ch.WH_WORDS | ch.WHETHER_WORDS), None)
    return None if wh is None else ("replace", wh)


def edit(gloss, kind, position, word):
    """`gloss` with `word` inserted before the word at `position`, or replacing it (keeping a clitic: what's -> that's)."""
    words = gloss.split()
    if kind == "insert":
        words.insert(position, word)
    else:
        words[position] = word + words[position][len(re.match(r"[A-Za-z]+", words[position]).group()):]
    return " ".join(words)


def edits(pool, new_category, word, sites, glosses):
    """Rows of `pool` (verb rows) with an edit site whose gloss word matches the parse: the new gloss
    and, for interrogatives, whether the edit keeps the sentence grammatical."""
    rows = []
    for row in pool.itertuples():
        nodes, position = sites[row.id]
        verb = target_node(nodes, row.lemma)
        site = (declarative_site if new_category == "interrogative" else interrogative_site)(verb)
        if site is None or site[1].i not in position:
            continue
        kind, node = site
        words = glosses[row.id].split()
        at = position[node.i]
        if not words[at].lower().startswith(node.lower_.lower()):
            continue
        following = words[at + 1].lower() if at + 1 < len(words) else ""
        # a bare wh-word (I don't know why) becomes the pronoun 'that', not a declarative clause
        adjunct = (row.detail != "wh_bare" and node.dep_ in ("advmod", "mark")
                   and (ch._word(node) in GRAMMATICAL or (ch._word(node) == "how" and following not in DEGREE)))
        grammatical = new_category == "interrogative" or adjunct
        rows.append({"id": row.id, "new_category": new_category, "grammatical": grammatical, "edit": kind,
                     "old_gloss": glosses[row.id], "new_gloss": edit(glosses[row.id], kind, at, word)})
    return pool.merge(pd.DataFrame(rows), on="id")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["remove", "relabel50", "relabel_even"], required=True)
    parser.add_argument("--parser", choices=["gra", "cait"], default="gra")
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--any-opener", action="store_true", help="relabel modes: pick interrogatives at random, not grammatical swaps first")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    utterances = ch.load_utterances(CACHE)
    tokens = ch.load_target_tokens(CACHE)
    verbs = load_verbs(args.parser, utterances, tokens)
    think_know = verbs[verbs.lemma.isin(["think", "know"])]
    before = counts(think_know)
    table = ch.category_table(think_know)
    sole = think_know[think_know.id.map(think_know.groupby("id").size()) == 1]
    is_ = lambda lemma, category: sole[sole.lemma.isin(lemma) & sole.category.eq(category)]
    summary = {"mode": args.mode, "parser": args.parser, "control": args.control, "any_opener": args.any_opener, "seed": args.seed}

    if args.mode == "remove":
        n = before["know"]["interrogative"] - before["know"]["declarative"]
        pools = [sole[sole.lemma == "know"], sole[sole.lemma == "think"]] if args.control else [is_(["know"], "interrogative"), is_(["think"], "declarative")]
        changed = pd.concat([pool.sample(n, random_state=args.seed) for pool in pools])
        out_utterances = utterances[~utterances.id.isin(changed.id)]
        after = counts(think_know[~think_know.id.isin(changed.id)])
        assert len(utterances) - len(out_utterances) == 2 * n
        for lemma in ("think", "know"):
            assert before[lemma]["total"] - after[lemma]["total"] == n
        if not args.control:
            assert after["know"]["declarative"] == after["know"]["interrogative"]
        summary["removed_per_verb"] = n
    else:
        target = 0.5 if args.mode == "relabel50" else ch.parallel_relabelling_even(table)
        need = ch.parallel_relabelling(table, [target]).iloc[0]
        n_think, n_know = int(np.ceil(need.think_decl_relabelled)), int(np.ceil(need.know_interrog_relabelled))
        if args.mode == "relabel_even":
            n_think = n_know = max(n_think, n_know)
        lemmas = (["think", "know"], ["think", "know"]) if args.control else (["think"], ["know"])
        decl, interrog = is_(lemmas[0], "declarative"), is_(lemmas[1], "interrogative")
        sites = trees(args.parser, set(decl.id) | set(interrog.id), utterances, tokens)
        glosses = utterances.set_index("id").gloss
        to_interrog = edits(decl, "interrogative", "whether", sites, glosses).sample(n_think, random_state=args.seed)
        to_decl = edits(interrog, "declarative", "that", sites, glosses)
        if args.any_opener:
            to_decl = to_decl.sample(n_know, random_state=args.seed)
        else:
            to_decl = pd.concat([to_decl[to_decl.grammatical].sample(frac=1, random_state=args.seed),
                                 to_decl[~to_decl.grammatical].sample(frac=1, random_state=args.seed)]).head(n_know)
        assert len(to_decl) == n_know, f"only {len(to_decl)} know interrogatives can be edited, {n_know} needed"
        changed = pd.concat([to_interrog, to_decl])
        new_gloss = changed.set_index("id").new_gloss
        out_utterances = utterances.assign(gloss=utterances.id.map(new_gloss).fillna(utterances.gloss))
        relabelled = think_know.assign(category=think_know.id.map(changed.set_index("id").new_category).fillna(think_know.category))
        after = counts(relabelled)
        for lemma in ("think", "know"):
            assert after[lemma]["total"] == before[lemma]["total"]
            assert after[lemma]["declarative"] + after[lemma]["interrogative"] == before[lemma]["declarative"] + before[lemma]["interrogative"]
        if not args.control:
            for lemma in ("think", "know"):
                assert abs(after[lemma]["p_interrog_of_clausal"] - target) < 1e-3, (lemma, after[lemma], target)
        assert (out_utterances.gloss != utterances.gloss).sum() == len(changed)
        summary |= {"target_p_interrog": float(target), "think_decl_to_interrog": n_think, "know_interrog_to_decl": n_know,
                    "edited_by_lemma": {f"{lemma} -> {category}": int(k) for (lemma, category), k in changed.groupby(["lemma", "new_category"]).size().items()},
                    "ungrammatical_edits": int((~changed.grammatical).sum())}

    out = CACHE / "ablations" / f"{args.mode}{'_anyopener' if args.any_opener else ''}{'_control' if args.control else ''}_{args.parser}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    out_utterances.to_parquet(out / "utterances.parquet", index=False)
    columns = ["id", "lemma", "form", "category", "detail", "speaker_role", "corpus_name", "transcript_id"]
    columns += ["new_category", "grammatical", "edit", "old_gloss", "new_gloss"] if args.mode != "remove" else ["gloss"]
    changed[columns].to_csv(out / "changed.csv", index=False)
    summary |= {"utterances_before": len(utterances), "utterances_after": len(out_utterances), "before": before, "after": after}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
