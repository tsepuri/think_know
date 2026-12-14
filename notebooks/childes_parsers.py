import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import re
    import sys

    import marimo as mo
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    import pandas as pd

    ROOT = mo.notebook_dir().parent
    sys.path.insert(0, str(ROOT))
    import utils
    from scripts import childes as ch

    return ROOT, ch, mo, np, nx, pd, plt, re, utils


@app.cell
def _(mo):
    mo.md(r"""
    # Complement labels: comparing the parsers

    How the think/know complement labels in `childes_think_know.py` were checked and chosen: the
    complement rules on %gra (the CHILDES dependency tier) and on CAIT's parse, each scored against
    the UD_English-CHILDES gold trees and the hand annotations, the post hoc fixes to the rules,
    Qwen as a third vote, and the 2-of-3 majority pipeline the main notebook uses (CAIT's label with
    no majority). The rules themselves are described in *Complement classification* there.
    """)
    return


@app.cell
def _(ROOT, ch):
    CACHE = ROOT / "cache"
    utterances = ch.load_utterances(CACHE)
    return CACHE, utterances


@app.cell
def _(mo):
    mo.md(r"""
    ## CAIT

    Cross-check: [CAIT](https://github.com/fpadovani/CAIT-Toolkit) (a RoBERTa-large biaffine
    parser trained on the hand-checked UD_English-CHILDES trees, with CAIT's Stanza POS tagger)
    runs the same rules on its own parse of every utterance with a mental-verb form. It runs in a
    separate environment (`scripts/cait_parse.py`, about an hour on CPU) and is cached in
    `cache/childes_mental_verb_cait.parquet`. Its input is the gloss split into UD words
    (*what's* → *what 's*, *don't* → *do n't*), with `i` capitalized and a final `?` for
    question-type utterances, `.` otherwise. The known-answer check below uses the benchmark's
    think/know single sentences, which carry `embedded_type` labels with the same names and have
    no CHILDES parse. Benchmark `none` includes parentheticals, which the rules split into
    `left_clause` by design. (The earlier spaCy cross-check is in `archive/childes_think_know_spacy.py`.)
    """)
    return


@app.cell
def _(CACHE, ch, pd, utterances):
    # the post hoc pipeline (post_hoc=True, the default): retraced words dropped, discourse know
    # what/who, uninverted polar questions; it is compared with the original pipeline in "Post hoc fixes" below
    target_tokens = ch.load_target_tokens(CACHE)
    _speaker = lambda v: v.assign(speaker=v.speaker_role.eq("Target_Child").map({True: "target child", False: "other speakers"}))
    gra_verbs = _speaker(ch.classify_gra_utterances(target_tokens, utterances))
    gra_think_know = gra_verbs[gra_verbs.lemma.isin(["think", "know"])]
    cait_parses = pd.read_parquet(CACHE / "childes_mental_verb_cait.parquet")
    # other spellings %mor tags as the verb (fink, knowed, thinked) count for CAIT too, in their own utterances
    cait_verbs = ch.classify_cait(cait_parses, utterances, variants=ch.variant_targets(gra_verbs))
    qwen_labels = ch.load_qwen_labels(CACHE)
    # think/know labels used from here on: a 2-of-3 vote of %gra, CAIT and Qwen on the clausal decision,
    # CAIT's label with no majority (ch.majority_verbs; see "Labels for the ablation" below). Other
    # mental verbs keep %gra's labels. gra_verbs / gra_think_know and cait_verbs are the parsers alone.
    think_know = ch.majority_verbs(gra_verbs, cait_verbs, qwen_labels)
    verbs = pd.concat([gra_verbs[~gra_verbs.lemma.isin(["think", "know"])], think_know], ignore_index=True)
    return (
        cait_parses,
        cait_verbs,
        gra_think_know,
        gra_verbs,
        target_tokens,
        think_know,
    )


@app.cell
def _(CACHE, ROOT, ch, pd):
    # CAIT parses of these sentences: scripts/cait_parse.py --benchmark
    _s = pd.read_csv(ROOT / "benchmark" / "data" / "sentences_with_variants.csv")
    _s = _s[_s.matrix_verb.isin(["think", "know"]) & (_s.paradigm == "single_sentence")].drop_duplicates("sentence")
    _verbs = ch.classify_cait(pd.read_parquet(CACHE / "benchmark_cait.parquet"), pd.DataFrame({"id": [], "gloss": []}))
    _verbs = _verbs[_verbs.lemma.isin(["think", "know"])]
    _pred = _s.sentence.map(_verbs.drop_duplicates("id").set_index("id").category).fillna("no verb found")
    benchmark_check = pd.crosstab(_s.embedded_type.rename("benchmark label").to_numpy(), _pred.rename("classifier").to_numpy())
    benchmark_check.index.name, benchmark_check.columns.name = "benchmark label", "classifier"
    benchmark_check
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Accuracy against gold trees

    [UD_English-CHILDES](https://github.com/UniversalDependencies/UD_English-CHILDES) has hand-checked
    UD trees for ~48k CHILDES utterances (copied from the
    [CAIT toolkit](https://github.com/fpadovani/CAIT-Toolkit) repo into `cache/ud_english_childes/`,
    with CAIT's own predictions on the test split). The reference label is the rules applied to the
    gold tree, so this measures parse errors, not rule errors. %gra is matched to gold sentences by
    corpus and gloss and scored on all three splits. CAIT was trained on the train split, so it is
    scored on test only, twice: as run here on the childes-db gloss (our tokenization and CAIT's
    POS tagger), and on the gold words and POS tags (CAIT's own test predictions).
    """)
    return


@app.cell
def _(CACHE, cait_verbs, ch, gra_verbs, pd, utterances):
    _dir = CACHE / "ud_english_childes"
    _splits = {s: ch.read_conllu(_dir / f"en_childes-ud-{s}.conllu") for s in ("train", "dev", "test")}
    _cait = ch.classify_conllu(ch.read_conllu(_dir / "supar_childes_roberta_test.conllu"), _splits["test"])


    def _childes_db(classified, sentences):
        # classified childes-db gra_verbs, keyed like classify_conllu rows of `sentences`
        ids = ch.gold_utterance_ids(sentences, utterances).rename("id").reset_index()
        return classified.assign(k=classified.groupby(["id", "lemma"]).cumcount()).merge(ids, on="id")


    _all = [s for split in _splits.values() for s in split]
    _rows = {}
    for _scope, _lemmas in [("think+know", ["think", "know"]), ("all gra_verbs", list(ch.TARGET_FORMS))]:
        _keep = lambda d: d[d.lemma.isin(_lemmas)]
        _gold_all, _gold_test = _keep(ch.classify_conllu(_all)), _keep(ch.classify_conllu(_splits["test"]))
        _rows[("all splits", "%gra", _scope)] = ch.gold_accuracy(_gold_all, _childes_db(gra_verbs, _all))
        _rows[("test", "%gra", _scope)] = ch.gold_accuracy(_gold_test, _childes_db(gra_verbs, _splits["test"]))
        _rows[("test", "CAIT (childes-db gloss)", _scope)] = ch.gold_accuracy(_gold_test, _childes_db(cait_verbs, _splits["test"]))
        _rows[("test", "CAIT (gold words + POS)", _scope)] = ch.gold_accuracy(_gold_test, _cait)
    pd.DataFrame(_rows).T.rename_axis(["gold", "parse", "gra_verbs"]).astype({"n": int, "n_clausal": int}).round(3)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### %gra vs. CAIT

    Matching each utterance's $k$-th token of each verb across the two parses. Agreement is reported
    over all matched tokens, over those that either parse calls declarative or interrogative, and
    over those both do; the crosstab (think and know; rows %gra, columns CAIT) covers the middle set.
    """)
    return


@app.cell
def _(cait_verbs, gra_verbs, pd):
    _k = lambda v: v.assign(k=v.groupby(["id", "lemma"]).cumcount())
    matched = _k(gra_verbs).merge(_k(cait_verbs)[["id", "lemma", "k", "category", "detail"]], on=["id", "lemma", "k"], suffixes=("_gra", "_cait"))
    _clausal = ["declarative", "interrogative"]
    _either = matched.category_gra.isin(_clausal) | matched.category_cait.isin(_clausal)
    _both = matched.category_gra.isin(_clausal) & matched.category_cait.isin(_clausal)
    _agree = matched.category_gra == matched.category_cait
    _tk = matched.lemma.isin(["think", "know"])
    print(f"{len(matched):,} matched verb tokens; categories agree on {_agree.mean():.1%}")
    print(f"either parse clausal: {_either.sum():,} tokens, agree on {_agree[_either].mean():.1%}")
    print(f"both parses clausal: {_both.sum():,} tokens, agree on {_agree[_both].mean():.1%}")
    _x = matched[_either & _tk]
    pd.crosstab([_x.lemma, _x.category_gra.rename("%gra")], _x.category_cait.rename("CAIT"))
    return (matched,)


@app.cell
def _(ch, matched, utterances):
    # think/know tokens where either parse says declarative or interrogative and the two disagree,
    # up to 10 per (%gra category, CAIT category) pair
    _clausal = ["declarative", "interrogative"]
    disagreements = matched[
        matched.lemma.isin(["think", "know"])
        & (matched.category_gra != matched.category_cait)
        & (matched.category_gra.isin(_clausal) | matched.category_cait.isin(_clausal))
    ]
    _sample = disagreements.sample(frac=1, random_state=0).groupby(["lemma", "category_gra", "category_cait"]).head(10)
    ch.with_context(_sample, utterances).sort_values(["lemma", "category_gra", "category_cait"])[
        ["id", "lemma", "category_gra", "detail_gra", "category_cait", "detail_cait", "context"]
    ]
    return (disagreements,)


@app.cell
def _(
    cait_parses,
    cait_verbs,
    ch,
    gra_verbs,
    mo,
    nx,
    pd,
    plt,
    target_tokens,
    think_know,
    utterances,
):
    def _draw(ax, words, title):
        """Dependency tree of (index, word, head index or None, relation) tuples: x by word order,
        y by depth, mental verbs in orange."""
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        if not words:
            ax.text(0.5, 0.5, "no parse", ha="center", va="center", color="#8a8984", transform=ax.transAxes)
            return
        graph = nx.DiGraph()
        graph.add_nodes_from(i for i, *_ in words)
        graph.add_edges_from((h, i, {"rel": r}) for i, _, h, r in words if h is not None)
        order = {i: n for n, (i, *_) in enumerate(sorted(words))}
        depth = {i: len(nx.ancestors(graph, i)) for i in graph}
        pos = {i: (order[i], -depth[i]) for i in graph}
        lemmas = {f for fs in ch.TARGET_FORMS.values() for f in fs}
        colors = ["#eb6834" if w in lemmas else "#cde2fb" for _, w, *_ in sorted(words)]
        nx.draw_networkx_nodes(graph, pos, nodelist=[i for i, *_ in sorted(words)], node_color=colors, node_size=500, ax=ax)
        nx.draw_networkx_labels(graph, pos, labels={i: w for i, w, *_ in words}, font_size=8, ax=ax)
        nx.draw_networkx_edges(graph, pos, arrows=True, arrowsize=10, node_size=500, edge_color="#8a8984", ax=ax)
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=nx.get_edge_attributes(graph, "rel"), font_size=7, font_color="#52514e", ax=ax)


    def compare_parses(utterance_id):
        """%gra and CAIT trees of one utterance side by side, with each parse's classification of its mental verbs."""
        rows = target_tokens[(target_tokens.utterance_id == utterance_id) & target_tokens.gra_index.notna()]
        gra = [(t.i, t.lower_, t.head.i if t.head is not None else None, t.dep_) for t in ch.gra_tree(rows).values()]
        gloss, kind = utterances.loc[utterances.id == utterance_id, ["gloss", "type"]].iloc[0]
        parse = cait_parses[cait_parses.id == utterance_id]
        cait = [] if parse.empty else [
            (i, w.lower(), h or None, r) for i, (w, h, r) in enumerate(zip(*parse.iloc[0][["words", "heads", "rels"]]), 1) if r != "punct"
        ]
        fig, (left, right) = plt.subplots(1, 2, figsize=(16, 4.5))
        _draw(left, gra, "%gra")
        _draw(right, cait, "CAIT")
        fig.tight_layout()
        classified = pd.concat({"%gra": gra_verbs[gra_verbs.id == utterance_id], "CAIT": cait_verbs[cait_verbs.id == utterance_id],
                                "majority (think/know)": think_know[think_know.id == utterance_id]}, names=["parse"])
        return mo.vstack([mo.md(f"**{gloss}** ({kind})"), fig, classified[["lemma", "form", "category", "detail", "polar"]]])

    return (compare_parses,)


@app.cell
def _(disagreements, mo):
    utterance_picker = mo.ui.dropdown(
        options={f"{r.id}: {r.text}"[:120]: r.id for r in disagreements.drop_duplicates("id").head(300).itertuples()},
        label="disagreement to inspect",
    )
    utterance_picker
    return (utterance_picker,)


@app.cell
def _(compare_parses, utterance_picker):
    compare_parses(utterance_picker.value) if utterance_picker.value else None
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Post hoc fixes

    *Added 2026-11-16 (1, 2), 2026-11-23 (3, and 2 extended) and 2026-11-30 (2 extended to
    subjectless know), after comparing the parsers with the human annotations*. The rest of the notebook uses the post hoc pipeline (`post_hoc=True`, the
    default); these tables compare it with the original pipeline (`post_hoc=False`):

    1. **Retraced words.** CHAT marks repetitions and retracings (*I think [/] I think*, *went [/]
       went*); childes-db keeps those words as tokens with no part of speech and no %gra, and %gra
       parses the rest of the utterance. The original pipeline skipped any utterance with such a
       token, losing 5.9% of mental-verb utterances, and gave CAIT the whole gloss. The fix drops
       the retraced words instead (`ch.is_retraced`), for both parsers; previously parsed
       utterances are unchanged.
    2. **Discourse *know what/who*.** The turn of phrase (*you know what? I'm hungry*, *but you know
       what, if you put these together...*, *I know what, let's play cards*) was a bare-wh
       interrogative. It is now its own category, `discourse` (`ch._discourse_know`): a bare *what*
       or *who* right after an uninverted, unnegated *you know*, or *I know* as the utterance's root,
       with no dependents and no clause of *know*'s after it. *you know what that is*, *I don't know
       what*, *do you know what it is* and the sluice *I think I know who* stay interrogative. It
       relabels 2,354 think/know tokens (2,198 *you know what*, 137 *I know what*). Against the v1
       coders, who have no such label, it counts as a parenthetical; v2 coders have a *you know
       what* matrix label.
       *Extended 2026-11-30* after two v2 false interrogatives (know-0218, CHI: *know what* | *I'm
       gonna paint dis*; know-0288, MOT: *know why* | *cause you got some on your mouth*): a root
       *know* with no subject, auxiliary or negation, followed by a bare *what* or *why*, is
       discourse too (*know what? we could go out*). That relabels 418 more tokens (364 *know
       what*, 54 *know why*; 316 from target children); 39 of 40 sampled were the turn of phrase.
    3. **Uninverted polar questions.** A polar question needn't have do-support: *you know what the
       weather is?* and *you think he was still hungry?* ask about the verb as much as *do you
       know...?* does. In a question-typed utterance, a root mental verb with a second-person
       subject before it is now polar (`ch.is_matrix_polar`); the end mark comes from the CHILDES
       utterance type for %gra and the final *?* for CAIT and the gold trees. First-person *I think
       it's broken, isn't it?* stays non-polar: the question is about the complement. It makes 7,662
       more clausal think/know tokens polar (19,692 → 27,354).

    4. **Pseudo-clefts under *think* are declarative** (added 2026-12-03, `ch._pseudo_cleft`). In
       think-0284 (v2), PAR1: *because I think what happened was Joe jumped into the paddling pool*,
       the complement is a declarative whose subject is the free relative *what happened*; both
       parsers took the *what*-clause as the complement and called it interrogative. Qwen's labels
       turned up many more (*I think what we need to do is…*, *I think what you need is a nap*).
       The rule: *what* first after *think* (past a filler or an adverb like *maybe*), then within 10
       words a copula with a verb or auxiliary before it (so *think what it is* stays an embedded
       question) and a word other than *there* after it. It relabels 91 %gra and 85 CAIT *think*
       interrogatives as declarative (97 tokens changed by both parsers); *think*'s interrogative share
       goes from 1.16% to 1.05% (%gra) and 1.00% to 0.91% (CAIT). In a sample of 40, one was wrong
       (*well think what helps fasten stuff or keep things that are stuck…*, an imperative with an
       embedded question). Left alone under *know*, where the same shape (*I know what you need is…*)
       is rarer and wasn't checked.

    The tables compare the original and post hoc pipelines on the think/know proportions, the gold
    trees (UD_English-CHILDES, which played no part in any fix; the reference labels are the
    same pipeline's rules on the gold trees), and %gra–CAIT agreement.
    """)
    return


@app.cell
def _(CACHE, ch, gra_think_know, pd, target_tokens, utterances):
    verbs_original = ch.classify_gra_utterances(target_tokens, utterances, post_hoc=False)
    cait_verbs_original = ch.classify_cait(pd.read_parquet(CACHE / "childes_mental_verb_cait_original.parquet"), utterances, post_hoc=False)
    _rows = {}
    for _name, _v in (("original", verbs_original[verbs_original.lemma.isin(["think", "know"])]), ("post hoc", gra_think_know)):
        _p = ch.bootstrap_p_interrog(_v)
        _counts = _v[_v.category.isin(["declarative", "interrogative"])].groupby(["lemma", "category"]).size().unstack()
        for _lemma in ("know", "think"):
            _rows[(_lemma, _name)] = {**_counts.loc[_lemma].to_dict(), **_p.loc[_lemma, ["p_interrog", "ci_low", "ci_high", "n_transcripts"]].to_dict()}
    pd.DataFrame(_rows).T.rename_axis(["lemma", "pipeline"]).astype({"declarative": int, "interrogative": int, "n_transcripts": int}).round(3)
    return cait_verbs_original, verbs_original


@app.cell
def _(
    CACHE,
    cait_verbs,
    cait_verbs_original,
    ch,
    gra_verbs,
    pd,
    utterances,
    verbs_original,
):
    _dir = CACHE / "ud_english_childes"
    _gold = [s for _split in ("train", "dev", "test") for s in ch.read_conllu(_dir / f"en_childes-ud-{_split}.conllu")]
    _test = ch.read_conllu(_dir / "en_childes-ud-test.conllu")


    def _keyed(classified, sentences):
        ids = ch.gold_utterance_ids(sentences, utterances).rename("id").reset_index()
        return classified.assign(k=classified.groupby(["id", "lemma"]).cumcount()).merge(ids, on="id")


    _tk = lambda d: d[d.lemma.isin(["think", "know"])]
    _acc = {}
    for _name, _post_hoc, _gra, _cait in (("original", False, verbs_original, cait_verbs_original), ("post hoc", True, gra_verbs, cait_verbs)):
        _g_all, _g_test = _tk(ch.classify_conllu(_gold, post_hoc=_post_hoc)), _tk(ch.classify_conllu(_test, post_hoc=_post_hoc))
        _acc[(_name, "%gra, all splits")] = ch.gold_accuracy(_g_all, _keyed(_gra, _gold))
        _acc[(_name, "CAIT, test")] = ch.gold_accuracy(_g_test, _keyed(_cait, _test))
    _k = lambda v: v.assign(k=v.groupby(["id", "lemma"]).cumcount())
    _agree = {}
    for _name, _gra, _cait in (("original", verbs_original, cait_verbs_original), ("post hoc", gra_verbs, cait_verbs)):
        _m = _tk(_k(_gra)).merge(_k(_cait)[["id", "lemma", "k", "category"]], on=["id", "lemma", "k"], suffixes=("_gra", "_cait"))
        _clausal = _m.category_gra.isin(["declarative", "interrogative"]) | _m.category_cait.isin(["declarative", "interrogative"])
        _same = _m.category_gra == _m.category_cait
        _agree[_name] = {"matched tokens": len(_m), "agree": _same.mean(), "either clausal": _clausal.sum(), "agree (either clausal)": _same[_clausal].mean()}
    _out = (
        pd.DataFrame(_acc).T.rename_axis(["pipeline", "parse vs gold (think+know)"]).astype({"n": int, "n_clausal": int}).round(3),
        pd.DataFrame(_agree).T.rename_axis("pipeline (think+know, %gra vs CAIT)").round(3),
    )
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Accuracy against hand annotations

    Two annotation sets, each scored on its own scale against %gra and CAIT, with the original
    pipeline and with the post hoc fixes (`scripts/annotation_agreement.py`):

    - **v1**, the latest saved export of the first app (`annotation/results/annotations_*.csv`): one
      complement label plus a polar tick. so and none are both *ellipsis*, and the parsers'
      discourse *know what* counts as a parenthetical.
    - **v2**, the latest copy of `think_know_annotation_v2` (`annotation/results/v2_*/annotations.jsonl`):
      a matrix label and an embedded label. The category is the embedded label, except that a
      matrix *you know what* is discourse and a matrix parenthetical or wh-question is that
      category; polar is a polar-question matrix. so, none and discourse stay apart.

    Qwen3.8-27B is scored the same way, with two prompts. **Prompt 2** gives the labels the majority
    pipeline uses: the coders' guidelines plus one clarification (*you know* + wh-clause). The
    **hill-climbed** prompt (`scripts/qwen_hillclimb.py`, candidate `c03_wh`) adds seven more
    clarifications, chosen on the dev half of the items judged by 2026-12-10. Half the items it is
    scored on here helped choose it, so its numbers are partly in-sample. On the held-out test half
    alone it scored 0.859 on declarative / interrogative / other, against prompt 2's 0.822.

    Every coder judgment counts (a double-coded item once per coder), `unclear` is dropped, a token a
    parser has no parse for counts as wrong. The bars are 95% intervals from a bootstrap over items
    (`aa.cluster_ci`): an item's judgments are resampled together, so a double-coded item isn't two
    independent data points. Where a source is right on every judgment, the interval is Wilson's,
    with n = the number of items. *Recall* is the share of judgments a parser matches: overall, and
    among the judgments where the coder said declarative, interrogative or polar. *Precision* is the
    share of the parser's declarative, interrogative or polar labels the coder agrees with. Polar is
    scored only on judgments the coder called clausal. The grey bars are inter-rater reliability on
    the same scale: on every randomly sampled item both coders labelled, each coder's judgment is
    scored against the other coder's.
    """)
    return


@app.cell
def _(ROOT, ch, mo, pd):
    from types import SimpleNamespace

    from scripts import annotation_agreement as aa

    _results = ROOT / "annotation" / "results"
    annotation_exports = {"v1": sorted(_results.glob("annotations_*.csv"))[-1], "v2": sorted(_results.glob("v2_*/annotations.jsonl"))[-1]}
    _key = pd.read_csv(ROOT / "annotation" / "data" / "items_key.csv")[["item", "gloss", "id", "lemma", "k"]]
    _labels = pd.concat([
        aa.load_labels(SimpleNamespace(csv=annotation_exports["v1"])).merge(aa.parser_labels(), on="item").assign(set="v1"),
        aa.v2_labels(annotation_exports["v2"]).merge(aa.parser_labels(aa.TO_SHARED_V2), on="item").assign(set="v2"),
    ], ignore_index=True).merge(_key[["item", "gloss"]], on="item")

    # Qwen's label per item, as a v2 category (aa.v2_category), and polar (a polar-question matrix):
    # - prompt 2 (ch.QWEN_RUN, the labels in the majority pipeline): on the item itself where it labelled the
    #   annotation item (the 700 original items), else on the corpus token (no polar);
    # - hill-climbed (scripts/qwen_hillclimb.py, candidate c07_base: prompt 2's clarification plus seven more, chosen on
    #   the dev half of the items judged by 2026-12-10, with the clause-initial *you know* rule of 2026-12-13 (a default the context can override) and the
    #   guidelines as of then): on the item, else prompt 2's. Earlier prompts' runs stay in cache/qwen/final.
    # every annotation item (cache/qwen/final, run_final.sh on node14) once it exists, else the hill-climb's dev + test items
    # the latest prompt's run over every annotation item: c11_d_all (2026-12-14: the clause-initial *you know* rule,
    # overridable by context, plus false starts, restarts, conditionals with a question main clause and quoted thoughts)
    # in thinking mode with an 11,000-token reasoning budget (QWEN_THINKING=1, QWEN_MAX_LEN=16384; where the reasoning
    # still ran past it, c07's plain answer), else the earlier runs: c07 thinking (5,000 tokens), c07, c03
    _runs = [ROOT / "cache" / "qwen" / "final" / f"{_c}.jsonl" for _c in ("c11_d_all_thinking16k", "c07_base_thinking", "c07_base", "c03_wh")]
    qwen_hillclimbed_path = next(_r for _r in _runs if _r.exists())
    qwen_hillclimbed_fallback = ROOT / "cache" / "qwen" / "final" / "c07_base.jsonl"
    qwen_hillclimbed_split = pd.read_csv(ROOT / "cache" / "qwen" / "hillclimb" / "split.csv").set_index("item").split


    def _item_qwen(path, fallback=None):
        _q = pd.read_json(path, lines=True).drop_duplicates("item", keep="last").set_index("item")
        if fallback is not None and fallback != path and fallback.exists():
            _f = pd.read_json(fallback, lines=True).drop_duplicates("item", keep="last").set_index("item")
            _gap = _q.matrix.isna() | _q.embedded.isna()
            _q.loc[_gap, ["matrix", "embedded"]] = _f.reindex(_q.index[_gap])[["matrix", "embedded"]].to_numpy()
        _q = _q.fillna({"matrix": "unclear", "embedded": "unclear"})
        return aa.v2_category(_q), _q.matrix == "polar_question"


    _token = pd.Series((_key.id.astype(str) + ":" + _key.lemma + ":" + _key.k.astype(str)).values, index=_key.item)
    _corpus_q = _token.map(ch.load_qwen_labels(ROOT / "cache").replace(aa.TO_SHARED_V2))
    (_p2, _p2_polar), (_hc, _hc_polar) = _item_qwen(ROOT / "cache" / "qwen" / ch.QWEN_RUN / "annotation.jsonl"), _item_qwen(qwen_hillclimbed_path, qwen_hillclimbed_fallback)
    _labels["qwen"] = _labels.item.map(_p2).fillna(_labels.item.map(_corpus_q))
    _labels["qwen_polar"] = _labels.item.map(_p2_polar).fillna(False).astype(bool)
    _labels["qwen_hc"] = _labels.item.map(_hc).fillna(_labels.qwen)
    _labels["qwen_hc_polar"] = _labels.item.map(_hc_polar).fillna(_labels.qwen_polar).astype(bool)
    qwen_hillclimbed_missing = int(_labels.item.map(_hc).isna().sum())
    # v1's scale: so and none are ellipsis, discourse you know what a parenthetical
    for _col in ("qwen", "qwen_hc"):
        _labels[_col] = _labels[_col].where(_labels.set == "v2", _labels[_col].replace({"so": "ellipsis", "none": "ellipsis", "discourse": "parenthetical"}))
    qwen_sources = {"qwen": "Qwen prompt 2", "qwen_hc": "Qwen hill-climbed"}

    # items sampled for parser disagreement (add_disagreement_items.py) would bias these estimates
    annotation_scored = _labels[(_labels.human != "unclear") & (_labels.source != "disagreement")].reset_index(drop=True)
    annotation_disagreement = _labels[(_labels.source == "disagreement") & (_labels.set == "v2") & (_labels.human != "unclear")].reset_index(drop=True)


    def _score(hits, items, source, panel, subset):
        # each item counts once (aa.item_mean): n is items, k the summed item scores
        _p, _k, _n = aa.item_mean(hits, items.loc[hits.index])
        _lo, _hi = aa.cluster_ci(hits, items.loc[hits.index])
        return {"parse": source, "panel": panel, "subset": subset, "k": _k, "n": _n, "p": _p, "lo": _lo, "hi": _hi}


    def _scores(frame, said, said_polar, source):
        _clausal = frame.human.isin(aa.CLAUSAL)
        _out = [_score(said == frame.human, frame.item, source, "accuracy", "overall")]
        for _category in aa.CLAUSAL:
            _truth = frame.human == _category
            _out.append(_score((said == _category)[_truth], frame.item, source, "accuracy", _category))
            _out.append(_score(_truth[said == _category], frame.item, source, "precision", _category))
        _out.append(_score(said_polar[_clausal & frame.polar], frame.item, source, "accuracy", "polar"))
        _out.append(_score(frame.polar[_clausal & said_polar], frame.item, source, "precision", "polar"))
        return _out


    # inter-rater reliability on the same scale: on every item two coders labelled (the overlap items and the
    # double-coded queue, scripts/recode_items.py), each coder's judgment is scored against the other's (so recall
    # and precision are both specific agreement); both directions of a pair are one item to the bootstrap
    _both = _labels[["set", "item", "annotator", "human", "polar", "source"]]
    annotation_pairs = _both.merge(_both.drop(columns="source"), on=["set", "item"], suffixes=("", "_other")).query("annotator != annotator_other")
    annotation_pairs = annotation_pairs[(annotation_pairs.human != "unclear") & (annotation_pairs.human_other != "unclear")].reset_index(drop=True)
    _random_pairs = annotation_pairs[annotation_pairs.source != "disagreement"]
    annotation_sources = {**aa.PARSES, **qwen_sources, "coders": "coder vs coder (IRR)"}

    _rows, _summary = [], []
    for _set, _scored in annotation_scored.groupby("set"):
        _pairs = _random_pairs[_random_pairs.set == _set]
        _set_rows = [*(_r for _parse in [*aa.PARSES, *qwen_sources] for _r in _scores(_scored, _scored[_parse], _scored[f"{_parse}_polar"], _parse)),
                     *_scores(_pairs, _pairs.human_other, _pairs.polar_other.astype(bool), "coders")]
        _rows += [{"set": _set, **_r} for _r in _set_rows]
        _once = _pairs[_pairs.annotator < _pairs.annotator_other]
        _summary.append(f"**{_set}** (`{annotation_exports[_set].relative_to(_results)}`): {len(_scored)} judgments of {_scored.item.nunique()} items "
                        f"({_scored.annotator.value_counts().to_dict()}; {((_labels.set == _set) & (_labels.human == 'unclear')).sum()} unclear dropped). "
                        f"IRR: {_once.item.nunique()} items both coders labelled, agreement {(_once.human == _once.human_other).mean():.2f}, "
                        f"Cohen's κ {aa.cohen_kappa(_once.human, _once.human_other):.2f}")
    annotation_accuracy = pd.DataFrame(_rows)

    mo.vstack([
        mo.md("\n\n".join(_summary) + f"\n\nQwen hill-climbed has no label for {qwen_hillclimbed_missing} judgments (items judged after its run), which take prompt 2's."),
        annotation_accuracy.assign(score=lambda d: d.p.map("{:.2f}".format) + " (" + d.k.map("{:g}".format) + "/" + d.n.astype(str) + " items)")
        .pivot(index=["set", "panel", "subset"], columns="parse", values="score")[list(annotation_sources)].rename(columns=annotation_sources)
        .reindex(["overall", *aa.CLAUSAL, "polar"], level="subset"),
    ])
    return (
        aa,
        annotation_accuracy,
        annotation_disagreement,
        annotation_pairs,
        annotation_scored,
        annotation_sources,
        qwen_hillclimbed_missing,
        qwen_hillclimbed_split,
    )


@app.cell
def _(CACHE, aa, annotation_accuracy, annotation_sources, np, plt, utils):
    _colors = {"gra_original": "#a9c8ef", "gra": "#2a78d6", "cait_original": "#f5bf9c", "cait": "#eb6834", "qwen": "#f6d27a", "qwen_hc": "#eda100", "coders": "#8a8986"}
    _subsets = {"accuracy": ["overall", *aa.CLAUSAL, "polar"], "precision": [*aa.CLAUSAL, "polar"]}
    _sets = sorted(annotation_accuracy.set.unique())
    _fig, _axes = plt.subplots(len(_sets), 2, figsize=(13, 4 * len(_sets)), sharey=True, gridspec_kw={"width_ratios": [4, 3]}, squeeze=False)
    _width = 0.84 / len(annotation_sources)
    for _row, _set in zip(_axes, _sets):
        for _ax, (_panel, _order) in zip(_row, _subsets.items()):
            _d = annotation_accuracy[(annotation_accuracy.set == _set) & (annotation_accuracy.panel == _panel)]
            for _j, _parse in enumerate(annotation_sources):
                _p = _d[_d.parse == _parse].set_index("subset").reindex(_order)
                _x = np.arange(len(_order)) + (_j - (len(annotation_sources) - 1) / 2) * _width
                _ax.bar(_x, _p.p, _width * 0.9, color=_colors[_parse], label=annotation_sources[_parse])
                _ax.errorbar(_x, _p.p, yerr=[(_p.p - _p.lo).clip(lower=0), (_p.hi - _p.p).clip(lower=0)], fmt="none", ecolor="#52514e", elinewidth=1, capsize=2)
            _n = _d[_d.parse == "gra"].set_index("subset").n.reindex(_order)
            _irr = _d[_d.parse == "coders"].set_index("subset").n.reindex(_order)
            _ax.set_xticks(np.arange(len(_order)), [f"{_s}\n({_n[_s]} items; IRR {_irr[_s]})" for _s in _order] if _panel == "accuracy" else _order)
            _ax.set(ylim=(0, 1.05), title=f"{_set}: recall (overall, and among the coder's labels)" if _panel == "accuracy" else f"{_set}: precision (n varies by parser)")
            _ax.title.set_size(10)
            _ax.spines[["top", "right"]].set_visible(False)
        _row[0].set_ylabel("proportion of items")
    _handles, _labels = _axes[0, 0].get_legend_handles_labels()
    _fig.legend(_handles, _labels, frameon=False, fontsize=9, ncol=7, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    _fig.tight_layout(rect=(0, 0, 1, 0.96))
    utils.save_figure(_fig, str(CACHE / "figures" / "annotation_accuracy.png"))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Declarative and interrogative: %gra, CAIT and the two combined

    Recall, precision and F1 for the two clausal categories, post hoc pipeline, against each coder
    judgment (as above). **Combined** takes a token as declarative or interrogative if either parser
    does: when one says clausal and the other doesn't, the clausal label wins; when one says
    declarative and the other interrogative, the token is a *conflict* and is left out of the combined
    scores (counted below, in the annotated sets and in the whole corpus). %gra, CAIT and Qwen (prompt 2
    and hill-climbed, as above) are scored on every judgment, so the combined row's n is smaller by the
    conflicts. Intervals: bootstrap over items, as above.
    """)
    return


@app.cell
def _(aa, annotation_scored, cait_verbs, gra_think_know, mo, pd):
    _clausal = list(aa.CLAUSAL)


    def combine_parses(gra, cait):
        """(combined label, conflict mask): the clausal label if either parser gives one, %gra's otherwise;
        a conflict where one says declarative and the other interrogative."""
        _label = gra.where(gra.isin(_clausal), cait.where(cait.isin(_clausal), gra))
        return _label, gra.isin(_clausal) & cait.isin(_clausal) & (gra != cait)


    def _prf(truth, said, category, items):
        # each item counts once (aa.item_mean); n_coder / n_parser are items
        _t, _s = truth == category, said == category
        (_r, _, _nt), (_p, _, _ns) = aa.item_mean(_s[_t], items[_t]), aa.item_mean(_t[_s], items[_s])
        return {"n_coder": _nt, "n_parser": _ns, "recall": _r, "precision": _p, "f1": aa.item_f1(_s, _t, items, n_boot=1)[0],
                **dict(zip(("recall_lo", "recall_hi"), aa.cluster_ci(_s[_t], items[_t]))),
                **dict(zip(("precision_lo", "precision_hi"), aa.cluster_ci(_t[_s], items[_s])))}


    _rows, _conflicts = [], []
    for _set, _d in annotation_scored.groupby("set"):
        _combined, _conflict = combine_parses(_d.gra, _d.cait)
        _conflicts.append(_d[_conflict].assign(combined="(conflict)"))
        for _parser, _keep, _said in (("%gra", None, _d.gra), ("CAIT", None, _d.cait), ("combined", ~_conflict, _combined),
                                      ("Qwen prompt 2", None, _d.qwen), ("Qwen hill-climbed", None, _d.qwen_hc)):
            _keep = slice(None) if _keep is None else _keep
            for _category in _clausal:
                _rows.append({"set": _set, "parser": _parser, "category": _category, **_prf(_d.human[_keep], _said[_keep], _category, _d.item[_keep])})
    clausal_scores = pd.DataFrame(_rows)
    annotation_conflicts = pd.concat(_conflicts)[["set", "item", "lemma", "annotator", "human", "gra", "cait", "gloss"]]

    # the same rule over every think/know token both parsers classified
    _k = lambda v: v.assign(k=v.groupby(["id", "lemma"]).cumcount())
    _tk = _k(gra_think_know).merge(_k(cait_verbs)[["id", "lemma", "k", "category"]], on=["id", "lemma", "k"], suffixes=("_gra", "_cait"))
    _corpus_label, _corpus_conflict = combine_parses(_tk.category_gra, _tk.category_cait)
    _tk = _tk.assign(category_combined=_corpus_label.where(~_corpus_conflict, "(conflict)"))
    _share = lambda col: _tk[_tk[col].isin(_clausal)].groupby("lemma")[col].apply(lambda s: (s == "interrogative").mean())
    combined_shares = pd.DataFrame({
        "conflicts": _corpus_conflict.groupby(_tk.lemma).sum(),
        "clausal (combined)": _tk.category_combined.isin(_clausal).groupby(_tk.lemma).sum(),
        "p_interrog %gra": _share("category_gra"), "p_interrog CAIT": _share("category_cait"), "p_interrog combined": _share("category_combined"),
    })

    _fmt = clausal_scores.assign(
        recall=lambda d: d.recall.map("{:.2f}".format) + " [" + d.recall_lo.map("{:.2f}".format) + ", " + d.recall_hi.map("{:.2f}".format) + "]",
        precision=lambda d: d.precision.map("{:.2f}".format) + " [" + d.precision_lo.map("{:.2f}".format) + ", " + d.precision_hi.map("{:.2f}".format) + "]",
        f1=lambda d: d.f1.map("{:.2f}".format),
    ).set_index(["set", "category", "parser"])[["n_coder", "n_parser", "recall", "precision", "f1"]].sort_index()
    mo.vstack([
        _fmt,
        mo.md(f"**Conflicts in the annotated sets** (one parser declarative, the other interrogative): "
              f"{annotation_conflicts.groupby('set').size().reindex(['v1', 'v2'], fill_value=0).to_dict()}"),
        annotation_conflicts,
        mo.md(f"**Whole corpus** ({len(_tk):,} think/know tokens both parsers classified): {int(_corpus_conflict.sum()):,} conflicts "
              f"({_corpus_conflict.sum() / _tk.category_combined.isin(_clausal + ['(conflict)']).sum():.2%} of tokens either parser calls clausal)."),
        combined_shares.style.format({"p_interrog %gra": "{:.2%}", "p_interrog CAIT": "{:.2%}", "p_interrog combined": "{:.2%}", "clausal (combined)": "{:,}"}),
    ])
    return (clausal_scores,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Disagreements between %gra and CAIT, and how to combine them

    The combined parser should catch every clausal complement: if either parser says declarative or
    interrogative, use it. That leaves two questions, answered here from the 100 disagreement items
    (`scripts/add_disagreement_items.py`, labelled on the v2 site and kept out of every accuracy
    estimate above, since they were picked for being hard):

    1. **When they conflict** (one says declarative, the other interrogative), which one to trust.
       Rare: about 0.5% of tokens both call clausal. But for *think* the conflicts are a large share
       of the interrogatives.
    2. **When only one says clausal**, whether its label is right, or the other parser's (none,
       discourse, matrix wh-question) is.

    Each judged cell's accuracy is weighted by its corpus count, so a rule is judged by how many
    tokens it gets right, not by how many judged items. Each cell has only 5 to 13 judged items, so
    the intervals are wide.
    """)
    return


@app.cell(hide_code=True)
def _(
    aa,
    annotation_disagreement,
    cait_verbs,
    gra_think_know,
    mo,
    np,
    pd,
    plt,
):
    from scripts.add_disagreement_items import STRATA as _STRATA

    _clausal = ["declarative", "interrogative"]
    _k = lambda v: v.assign(k=v.groupby(["id", "lemma"]).cumcount())
    parse_pairs = _k(gra_think_know).merge(_k(cait_verbs)[["id", "lemma", "k", "category"]], on=["id", "lemma", "k"], suffixes=("_gra", "_cait"))
    _g, _c = parse_pairs.category_gra, parse_pairs.category_cait
    # coder labels and parser labels share TO_SHARED_V2's names; raw parser names for the corpus
    _shared = {"matrix_wh": "matrix_wh_question", "left_clause": "parenthetical"}
    _title = {
        "gra_interrog_cait_decl": "%gra interrogative, CAIT declarative", "gra_decl_cait_interrog": "%gra declarative, CAIT interrogative",
        "gra_interrog_cait_discourse": "%gra interrogative, CAIT discourse", "gra_discourse_cait_interrog": "%gra discourse, CAIT interrogative",
        "clausal_vs_none": "one clausal, the other none", "clausal_vs_matrix_wh": "one clausal, the other matrix wh-question",
    }

    _rows = []
    for _stratum, _lemmas, _, _match in _STRATA:
        for _lemma in _lemmas:
            _d = annotation_disagreement[(annotation_disagreement.stratum == _stratum) & (annotation_disagreement.lemma == _lemma)]
            _n = len(_d)
            # the clausal label is what the union rule ('use it if either parser says clausal') would pick
            _union = _d.gra.where(_d.gra.isin(_clausal), _d.cait)
            _row = {"disagreement": _title[_stratum], "lemma": _lemma,
                    "corpus tokens": int(((parse_pairs.lemma == _lemma) & _match(_g, _c)).sum()), "judged": _n}
            for _name, _hits in (("%gra right", _d.gra == _d.human), ("CAIT right", _d.cait == _d.human), ("union label right", _union == _d.human),
                                 ("Qwen prompt 2 right", _d.qwen == _d.human), ("Qwen hill-climbed right", _d.qwen_hc == _d.human)):
                _lo, _hi = aa.cluster_ci(_hits, _d.item) if _n else (np.nan, np.nan)
                _m, _k, _ni = aa.item_mean(_hits, _d.item)
                _row[_name] = f"{_k:g}/{_ni} [{max(_lo, 0):.2f}, {_hi:.2f}]" if _n else ""
                _row[f"_{_name}"] = _m if _n else np.nan
            _row["coders said"] = ", ".join(f"{_l} {_x}" for _l, _x in _d.human.value_counts().items())
            _rows.append(_row)
    disagreement_table = pd.DataFrame(_rows)

    # --- declarative vs interrogative conflicts: which tie-break is right most often, weighting each
    # direction's judged accuracy by how many corpus tokens it covers
    _conflict_strata = ["gra_interrog_cait_decl", "gra_decl_cait_interrog"]
    _tiebreaks = {"%gra": lambda d: d.gra, "CAIT": lambda d: d.cait,
                  "interrogative": lambda d: pd.Series("interrogative", d.index), "declarative": lambda d: pd.Series("declarative", d.index)}
    _rows = []
    for _lemma in ("think", "know"):
        _cells = [(s, m) for s, ls, _, m in _STRATA if s in _conflict_strata]
        _freq = {s: int(((parse_pairs.lemma == _lemma) & m(_g, _c)).sum()) for s, m in _cells}
        _total = sum(_freq.values())
        for _name, _pick in _tiebreaks.items():
            _right = sum(_freq[s] * (lambda d: (_pick(d) == d.human).mean())(annotation_disagreement[(annotation_disagreement.stratum == s) & (annotation_disagreement.lemma == _lemma)]) for s in _freq)
            _rows.append({"lemma": _lemma, "tie-break": _name, "conflicts in corpus": _total, "est. right": _right / _total,
                          "judged": int(annotation_disagreement[annotation_disagreement.stratum.isin(_conflict_strata) & (annotation_disagreement.lemma == _lemma)].shape[0])})
    tiebreak_table = pd.DataFrame(_rows)
    _best = tiebreak_table.loc[tiebreak_table.groupby("lemma")["est. right"].idxmax()].set_index("lemma")["tie-break"]


    # --- what each combined rule does to the corpus shares
    def combined_label(gra, cait, lemma, tiebreak=None, discourse_first=False, matrix_wh_first=False):
        """A combined %gra + CAIT category per token. Clausal if either parser says so; on a
        declarative/interrogative conflict, `tiebreak` ({lemma: '%gra' | 'CAIT' | category}) picks,
        None drops it ('(conflict)'). discourse_first / matrix_wh_first: either parser's discourse or
        matrix wh-question label beats a clausal one."""
        _label = gra.where(gra.isin(_clausal), cait.where(cait.isin(_clausal), gra))
        _conflict = gra.isin(_clausal) & cait.isin(_clausal) & (gra != cait)
        if tiebreak is None:
            _label = _label.where(~_conflict, "(conflict)")
        else:
            _pick = lemma.map(tiebreak)
            _broken = gra.where(_pick == "%gra", cait.where(_pick == "CAIT", _pick))
            _label = _label.where(~_conflict, _broken)
        for _first, _cat in ((discourse_first, "discourse"), (matrix_wh_first, "matrix_wh")):
            if _first:
                _label = _label.where(~((gra == _cat) | (cait == _cat)), _cat)
        return _label


    _rules = {
        "%gra alone": parse_pairs.category_gra,
        "CAIT alone": parse_pairs.category_cait,
        "union, conflicts dropped": combined_label(_g, _c, parse_pairs.lemma),
        "union, tie-break %gra": combined_label(_g, _c, parse_pairs.lemma, {"think": "%gra", "know": "%gra"}),
        "union, tie-break CAIT": combined_label(_g, _c, parse_pairs.lemma, {"think": "CAIT", "know": "CAIT"}),
        f"union, best tie-break per verb ({', '.join(f'{_l}: {_t}' for _l, _t in _best.items())})": combined_label(_g, _c, parse_pairs.lemma, _best.to_dict()),
        "recommended: best tie-break, discourse and matrix wh first": combined_label(_g, _c, parse_pairs.lemma, _best.to_dict(), True, True),
    }
    _rows = []
    for _name, _label in _rules.items():
        for _lemma in ("think", "know"):
            _l = _label[parse_pairs.lemma == _lemma]
            _d, _i = int((_l == "declarative").sum()), int((_l == "interrogative").sum())
            _rows.append({"rule": _name, "lemma": _lemma, "declarative": _d, "interrogative": _i, "p_interrog": _i / (_d + _i)})
    rule_shares = pd.DataFrame(_rows).pivot(index="rule", columns="lemma", values=["declarative", "interrogative", "p_interrog"]).reindex(list(_rules))

    # --- figure: each disagreement's corpus size against who the coder sided with
    _fig, _ax = plt.subplots(figsize=(9, 6.4))
    _t = disagreement_table.assign(label=lambda d: d.disagreement + " (" + d.lemma + ")")
    _y = np.arange(len(_t))
    _bars = {"%gra right": "#2a78d6", "CAIT right": "#eb6834", "Qwen prompt 2 right": "#f6d27a", "Qwen hill-climbed right": "#eda100"}
    for _j, (_name, _color) in enumerate(_bars.items()):
        _ax.barh(_y + (_j - 1.5) * 0.2, _t[f"_{_name}"], 0.18, color=_color, label=_name)
    for _yy, _f, _n in zip(_y, _t["corpus tokens"], _t.judged):
        _ax.text(1.02, _yy, f"{_f:,} tokens (judged {_n})", va="center", fontsize=8)
    _ax.set_yticks(_y, _t.label, fontsize=8)
    _ax.invert_yaxis()
    _ax.set_xlim(0, 1)
    _ax.set_xlabel("share of judged items where the coder agrees with the parser")
    _ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=8, frameon=False)
    _ax.set_title("Parser disagreements: who the coder sided with, and how common each is", fontsize=10)
    _fig.tight_layout()

    mo.vstack([
        _fig,
        mo.md("**Each disagreement type**, post hoc pipeline: corpus tokens of that kind, judged items (unclear dropped), "
              "how often each parser and Qwen (prompt 2, hill-climbed) matched the coder, and how often the *union* label (whichever parser said declarative or interrogative) did. "
              "Every coder judgment counts; intervals are a bootstrap over items."),
        mo.ui.table(disagreement_table[[c for c in disagreement_table.columns if not c.startswith("_")]], selection=None, show_column_summaries=False, page_size=20),
        mo.md("**Tie-breaks for declarative vs interrogative conflicts**: estimated share right over the corpus conflicts, each direction's judged accuracy weighted by its corpus count."),
        mo.ui.table(tiebreak_table.assign(**{"est. right": tiebreak_table["est. right"].map("{:.0%}".format)}), selection=None, show_column_summaries=False),
        mo.md("**What each rule does to the clausal shares** (every think/know token both parsers classified):"),
        rule_shares.style.format({c: ("{:.2%}" if c[0] == "p_interrog" else "{:,}") for c in rule_shares.columns}),
    ])
    return combined_label, parse_pairs, tiebreak_table


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Reading the disagreements** (v2 labels as of 2026-12-03; 81 judged items, one coder, so treat
    these as provisional):

    - **Declarative vs interrogative conflicts: neither parser is better overall.** Which one is right
      depends on the verb.
      - For *know*, the coder said interrogative whichever parser did: CAIT is right when %gra misses
        the wh-word (*I don't know who number two is*), and %gra is right when CAIT takes *if* for an
        adjunct (*I don't know if it's a boy*).
      - For *think*, the coder mostly said declarative: CAIT is right on *do you think if you said X,
        (that) Y*, where the *if* clause is a fronted conditional, and %gra on fragments.
      - So the best tie-break is the verb's own majority category. That is the direction of the
        asymmetry under study, so the shares should not lean on it. They don't need to: the conflicts
        are too rare to matter. Across every tie-break above, *know*'s interrogative share moves by
        0.6 points and *think*'s by 0.1.
    - **Discourse beats clausal.** Whenever either parser said *you know what* discourse and the other
      interrogative, the coder said discourse (12 of 12). The combined parser should take discourse
      from either parser rather than the interrogative.
    - **Matrix wh-question beats clausal for *think*.** In *what do you think…*, the coder said matrix
      wh-question every time (7 of 7), so the union's clausal label was always wrong. It was wrong in
      4 of 6 for *know*.
    - **Clausal vs none is the one that matters.** It is by far the commonest kind of disagreement
      (5,625 *know* and 2,116 *think* tokens), and the union's clausal label was right in only about
      half of the judged items (3 of 7 and 3 of 5). Most of the rest were parentheticals (*it's not
      very wet, who knows*). Taking either parser's clausal label maximizes recall, but it is also
      where most of the union's false clausal labels come from. This is the cell worth labelling more
      of before relying on the union.
    """)
    return


@app.cell(hide_code=True)
def _(annotation_disagreement, mo, parse_pairs, pd):
    _C = ["declarative", "interrogative"]
    _x = parse_pairs[(parse_pairs.category_gra.isin(_C) & (parse_pairs.category_cait == "none")) | ((parse_pairs.category_gra == "none") & parse_pairs.category_cait.isin(_C))]
    _x = _x.assign(clausal_by=_x.category_gra.isin(_C).map({True: "%gra", False: "CAIT"}),
                   label=_x.category_gra.where(_x.category_gra.isin(_C), _x.category_cait))
    _counts = pd.crosstab([_x.lemma, _x.clausal_by], _x.label, margins=True, margins_name="all")

    _j = annotation_disagreement[annotation_disagreement.stratum == "clausal_vs_none"]
    _j = _j.assign(clausal_by=_j.gra.isin(_C).map({True: "%gra", False: "CAIT"}), label=_j.gra.where(_j.gra.isin(_C), _j.cait))
    _judged = (_j.assign(right=_j.label == _j.human).groupby(["lemma", "clausal_by"])
               .agg(judged=("item", "size"), clausal_label_right=("right", "sum"), coders_said=("human", lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items()))))
    _judged_items = _j[["item", "lemma", "clausal_by", "label", "human", "gloss"]].rename(columns={"label": "clausal label", "human": "coder"}).sort_values(["lemma", "clausal_by", "item"])

    # random corpus examples of each direction, with %gra's detail (where %gra attached the verb when it says none)
    _examples = (_x.groupby(["lemma", "clausal_by", "label"]).sample(4, random_state=0).sort_values(["lemma", "clausal_by", "label"])
                 [["lemma", "clausal_by", "label", "detail", "gloss"]].rename(columns={"label": "clausal label", "detail": "%gra detail"}))

    mo.vstack([
        mo.md(r"""
    #### Clausal vs none: which parser says clausal

    %gra gives a clausal complement more often than CAIT does (*know*: 4,083 tokens vs 1,542;
    *think*: 1,207 vs 909), but neither parser's extra calls are clearly worse. In the random
    examples below, the errors depend on the construction rather than the parser:

    - **Filler *you know* + a clause** is the commonest error, made by whichever parser attaches the
      clause to *know*. From %gra: *you know I often wondered how that came about*. From CAIT: *you
      know when we go to the shop then we'll buy it*, *you know honestly I don't have any of the
      foods yet*. The clause isn't *know*'s complement.
    - **%gra-only *know* interrogatives** are often real *know if* complements that CAIT drops: *let
      me know if you change your mind*, *I don't know if they were more colorful*.
    - **CAIT-only *think* declaratives** are mostly relative clauses with a gap: *anything you noticed
      that you thought was kind of interesting*, *whatever you think would come naturally*. Counting
      these as declarative is defensible.
    - **Both parsers misread *if*/*when* clauses** as interrogative complements: conditionals (%gra:
      *I think if she doesn't know*) and *that when…* (CAIT: *I knew that when I was a little baby*).

    So the union's false clausal labels in this cell come mainly from filler *you know*, from either
    parser, and taking either parser's clausal label is otherwise reasonable. Extending the discourse
    rule to a clause-initial *you know* followed by a full clause would deal with most of them. The
    judged counts below are small.
    """),
        mo.md("**Corpus tokens**, by verb, which parser says clausal, and its label:"),
        _counts,
        mo.md("**Judged items** (v2, unclear dropped): how often the clausal label was the coder's"),
        _judged,
        mo.ui.table(_judged_items, selection=None, show_column_summaries=False, page_size=15),
        mo.md("**Random corpus examples** (4 per verb × parser × label); `%gra detail` is how %gra attached the verb, e.g. `root`, `parataxis` or `acl` when %gra says none:"),
        mo.ui.table(_examples.reset_index(drop=True), selection=None, show_column_summaries=False, page_size=32),
    ])
    return


@app.cell
def _(CACHE, aa, clausal_scores, np, plt, utils):
    _colors = {"%gra": "#2a78d6", "CAIT": "#eb6834", "combined": "#1baf7a", "Qwen prompt 2": "#f6d27a", "Qwen hill-climbed": "#eda100"}
    _metrics = ["recall", "precision", "f1"]
    _sets = sorted(clausal_scores.set.unique())
    _fig, _axes = plt.subplots(len(_sets), 2, figsize=(12, 3.8 * len(_sets)), sharey=True, squeeze=False)
    _width = 0.84 / len(_colors)
    for _row, _set in zip(_axes, _sets):
        for _ax, _category in zip(_row, aa.CLAUSAL):
            _d = clausal_scores[(clausal_scores.set == _set) & (clausal_scores.category == _category)].set_index("parser")
            for _j, _parser in enumerate(_colors):
                _x = np.arange(len(_metrics)) + (_j - (len(_colors) - 1) / 2) * _width
                _v = _d.loc[_parser, _metrics].astype(float).to_numpy()
                _lo = np.array([_d.loc[_parser, "recall_lo"], _d.loc[_parser, "precision_lo"], np.nan])
                _hi = np.array([_d.loc[_parser, "recall_hi"], _d.loc[_parser, "precision_hi"], np.nan])
                _ax.bar(_x, _v, _width * 0.9, color=_colors[_parser], label=_parser)
                _ax.errorbar(_x, _v, yerr=[np.clip(_v - _lo, 0, None), np.clip(_hi - _v, 0, None)], fmt="none", ecolor="#52514e", elinewidth=1, capsize=2)
                for _xi, _vi in zip(_x, _v):
                    _ax.annotate(f"{_vi:.2f}", (_xi, _vi), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=5.5, rotation=90)
            _n = _d.loc["%gra", "n_coder"]
            _ax.set_xticks(np.arange(len(_metrics)), _metrics)
            _ax.set(ylim=(0, 1.2), title=f"{_set}: {_category} (coder n = {_n})")
            _ax.title.set_size(10)
            _ax.spines[["top", "right"]].set_visible(False)
        _row[0].set_ylabel("score")
    _axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left", ncol=5)
    _fig.tight_layout()
    utils.save_figure(_fig, str(CACHE / "figures" / "annotation_clausal_prf.png"))
    return


@app.cell
def _(aa, annotation_scored, ch, mo, utterances):
    _parses = list(aa.PARSES)
    _columns = ["set", "item", "lemma", "annotator", "human", "polar", "matrix", "embedded", *_parses, "gra_polar", "cait_polar", "notes", "context"]
    _clausal = annotation_scored.human.isin(aa.CLAUSAL) | annotation_scored[_parses].isin(aa.CLAUSAL).any(axis=1)
    _all_agree = annotation_scored[_parses].eq(annotation_scored.human, axis=0).all(axis=1)
    _with_context = lambda d: ch.with_context(d, utterances, window=2)[_columns].rename(columns=aa.PARSES)
    annotation_disagreements = _with_context(annotation_scored[_clausal & ~_all_agree].sort_values(["set", "human", "lemma", "item"]))
    annotation_agreements = _with_context(
        annotation_scored[annotation_scored.human.isin(aa.CLAUSAL) & _all_agree]
        .drop_duplicates(["set", "item"])
        .sample(frac=1, random_state=0)
        .groupby(["set", "lemma", "human"]).head(6)
        .sort_values(["set", "human", "lemma", "item"])
    )
    _counts = annotation_disagreements.set.value_counts().sort_index().to_dict()
    mo.vstack([
        mo.md(f"**Declarative/interrogative disagreements** ({len(annotation_disagreements)}: {_counts}): the coder or any parser said "
              "declarative or interrogative, and at least one parser differs from the coder. `matrix` and `embedded` are the v2 coder's two labels."),
        mo.ui.table(annotation_disagreements, wrapped_columns=["context"], page_size=25, selection=None, show_column_summaries=False),
        mo.md("**Agreements** (sample of up to 6 per set, verb and category): the coder said declarative or interrogative and all four parses agree."),
        mo.ui.table(annotation_agreements, wrapped_columns=["context"], page_size=25, selection=None, show_column_summaries=False),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Labels for the ablation: accuracy, disagreements and choices

    The ablation datasets (`scripts/ablate_augment_dataset.py`, *Ablation planning* in `childes_think_know.py`) need two things
    from the labels: **counts** of each verb's declarative and interrogative complements, which set how many
    uses each manipulation changes, and a **pool** of tokens to remove or edit, which should really be of
    the category being edited. This section compares the label sources for both, using every coder
    judgment so far (`annotation_exports`, reloaded from the latest snapshot).

    **Label sources**, each scored on the clausal decision (declarative, interrogative, or other):

    - **%gra** and **CAIT**: the post hoc pipeline on each parse.
    - **Qwen (prompt 1 / 2)**: Qwen3.8-27B given the coders' guidelines (`scripts/qwen_label.py`). Prompt 2
      adds the *you know* + wh-clause clarification. Qwen labelled every corpus token where the parsers
      disagree and one says declarative or interrogative, plus 500 agreed tokens per verb × category.
    - **Union**: the combined rule from *Disagreements between %gra and CAIT* above. Either parser's
      clausal label counts, conflicts go to the per-verb tie-break, and discourse and matrix wh labels come first.
    - **Majority**: a 2-of-3 vote of %gra, CAIT and Qwen. Qwen is only needed where the parsers disagree.
      With no majority, CAIT's label. This is what the rest of the notebook and the ablation datasets use
      for think/know (`ch.majority_verbs`).
    """)
    return


@app.cell(hide_code=True)
def _(
    ROOT,
    aa,
    annotation_disagreement,
    annotation_scored,
    ch,
    combined_label,
    mo,
    parse_pairs,
    pd,
    tiebreak_table,
):
    _C = ["declarative", "interrogative"]
    _clausal = lambda s: s.where(s.isin(_C), "other")
    _QWEN = ROOT / "cache" / "qwen"
    _runs = {"Qwen (prompt 1)": "out", "Qwen (prompt 2)": "out_v2"}


    def _qwen(run, name):
        _q = pd.read_json(_QWEN / run / f"{name}.jsonl", lines=True)
        return pd.Series(aa.v2_category(_q.fillna("unclear")).values, index=_q.item)


    # Qwen's label per corpus token (<id>:<lemma>:<k>): every parser disagreement with a clausal label, plus the agreement sample
    qwen_tokens = {_name: pd.concat([_qwen(_run, "disagreement"), _qwen(_run, "agreement")]).groupby(level=0).first() for _name, _run in _runs.items()}
    _token = lambda d: d.id.astype(str) + ":" + d.lemma + ":" + d.k.astype(str)
    _tie = tiebreak_table.loc[tiebreak_table.groupby("lemma")["est. right"].idxmax()].set_index("lemma")["tie-break"].to_dict()
    _verb_prior = {"know": "interrogative", "think": "declarative"}


    def majority_label(gra, cait, qwen, lemma):
        """ch.majority_vote (the labels the notebook uses for think/know): a 2-of-3 vote of %gra, CAIT and Qwen
        on declarative / interrogative / other, CAIT's label with no majority. Returns (a full category: the
        clausal winner, or CAIT's or %gra's non-clausal category; the no-majority mask)."""
        _vote, _how = ch.majority_vote(gra, cait, qwen)
        _other = cait.where(~cait.isin(_C), gra.where(~gra.isin(_C), "none"))
        return _vote.where(_vote != "other", _other), _how == "CAIT fallback"


    def label_policies(frame, qwen):
        """Each labelling policy's category per token; `frame` has raw category_gra / category_cait and lemma,
        `qwen` maps policy name -> Qwen labels aligned with frame (NaN where Qwen didn't label)."""
        _g, _c, _l = frame.category_gra, frame.category_cait, frame.lemma
        _out = {"%gra": _g, "CAIT": _c, "union (tie-break per verb, discourse and matrix wh first)": combined_label(_g, _c, _l, _tie, True, True)}
        for _name, _q in qwen.items():
            _out[f"majority with {_name}"] = majority_label(_g, _c, _q, _l)[0]
        return _out


    # --- corpus: every think/know token both parsers classified
    _pp = parse_pairs.assign(token=_token(parse_pairs))
    corpus_policies = label_policies(_pp, {_n: _pp.token.map(_q) for _n, _q in qwen_tokens.items()})
    _rows, _abl = [], []
    for _name, _label in corpus_policies.items():
        _table = ch.category_table(_pp.assign(category=_label.values))
        _opts = ch.ablation_options(_table)
        _par = ch.parallel_relabelling(_table, [0.5])
        _row = {"policy": _name}
        for _lemma in ("know", "think"):
            _row[f"{_lemma} decl."] = int(_table.loc[_lemma, "declarative"])
            _row[f"{_lemma} interrog."] = int(_table.loc[_lemma, "interrogative"])
            _row[f"{_lemma} interrog. share"] = _table.loc[_lemma, "p_interrog_of_clausal"]
        _rows.append(_row)
        _abl.append({"policy": _name,
                     "1: remove (each verb)": _opts.uses_changed.iloc[1], "2: think decl. → interrog.": _opts.uses_changed.iloc[2],
                     "3: know interrog. → decl.": _opts.uses_changed.iloc[3],
                     "both to 50%: think": float(_par.think_decl_relabelled.iloc[0]), "both to 50%: know": float(_par.know_interrog_relabelled.iloc[0]),
                     "even: common share": ch.parallel_relabelling_even(_table)})
    policy_counts = pd.DataFrame(_rows).set_index("policy")
    policy_ablation = pd.DataFrame(_abl).set_index("policy")
    _maj, _nomaj = majority_label(_pp.category_gra, _pp.category_cait, _pp.token.map(qwen_tokens["Qwen (prompt 2)"]), _pp.lemma)
    corpus_no_majority = int(_nomaj.sum())
    _dz = _pp.assign(qwen=_pp.token.map(qwen_tokens["Qwen (prompt 2)"]))
    _dz = _dz[(_dz.category_gra != _dz.category_cait) & (_dz.category_gra.isin(_C) | _dz.category_cait.isin(_C))]
    _qn = _dz.qwen.replace({"matrix_wh_question": "matrix_wh", "parenthetical": "left_clause"})
    _g3, _c3, _q3 = _clausal(_dz.category_gra), _clausal(_dz.category_cait), _clausal(_dz.qwen.fillna("other"))
    _kinds = {
        "parsers disagree, at least one clausal": pd.Series(True, index=_dz.index),
        "exact categories: all three differ": _dz.qwen.notna() & (_qn != _dz.category_gra) & (_qn != _dz.category_cait),
        "clausal decision: three-way (decl., interrog., other)": (_g3 != _c3) & (_q3 != _g3) & (_q3 != _c3) & ~(_g3.isin(_C) & _c3.isin(_C)),
        "clausal decision: decl. vs interrog., Qwen neither": _g3.isin(_C) & _c3.isin(_C) & (_g3 != _c3) & (_q3 == "other"),
        "no Qwen label": _dz.qwen.isna(),
    }
    three_way_counts = pd.DataFrame({_k: _dz[_m].lemma.value_counts() for _k, _m in _kinds.items()}).T.fillna(0).astype(int)[["know", "think"]]
    three_way_counts["total"] = three_way_counts.sum(axis=1)

    # --- annotated items: each policy's label next to the coder's, on declarative / interrogative / other
    _items = pd.read_csv(ROOT / "annotation" / "data" / "items_key.csv")[["item", "id", "k"]]


    def _judged(frame):
        _f = frame.drop(columns=["id", "k"], errors="ignore").merge(_items, on="item")
        _f = _f.merge(parse_pairs[["id", "lemma", "k", "category_gra", "category_cait"]], on=["id", "lemma", "k"], how="left")
        _f = _f.dropna(subset=["category_gra", "category_cait"]).reset_index(drop=True)
        # Qwen labelled the 700 original items as items, the later disagreement items as corpus tokens
        _ql = {}
        for _n, _run in _runs.items():
            _ql[_n] = _f.item.map(_qwen(_run, "annotation")).fillna(_token(_f).map(qwen_tokens[_n]))
        _pol = label_policies(_f, _ql)
        _pol.update(_ql)
        return _f.assign(H=_clausal(_f.human)), {_n: _clausal(_p) for _n, _p in _pol.items()}


    _random, _random_pol = _judged(annotation_scored)
    _dis, _dis_pol = _judged(annotation_disagreement)
    _order = ["%gra", "CAIT", *_runs, "union (tie-break per verb, discourse and matrix wh first)", *[f"majority with {_n}" for _n in _runs]]


    def _cell(hits):
        _k, _n = int(hits.sum()), len(hits)
        return f"{_k / _n:.2f} ({_k}/{_n})" if _n else ""


    _rows = []
    for _name in _order:
        _p = _random_pol[_name]
        _row = {"labels": _name, "clausal decision right": _cell(_p == _random.H)}
        for _lemma, _cat in (("know", "interrogative"), ("know", "declarative"), ("think", "declarative"), ("think", "interrogative")):
            _m = _random.lemma == _lemma
            _row[f"{_lemma} {_cat[:6]}. recall"] = _cell((_p == _cat)[_m & (_random.H == _cat)])
            _row[f"{_lemma} {_cat[:6]}. precision"] = _cell((_random.H == _cat)[_m & (_p == _cat)])
        _rows.append(_row)
    random_scores = pd.DataFrame(_rows).set_index("labels")

    _names = {"gra_interrog_cait_decl": "1: %gra interrog., CAIT decl.", "gra_decl_cait_interrog": "1: %gra decl., CAIT interrog.",
              "gra_interrog_cait_discourse": "1: %gra interrog., CAIT discourse", "gra_discourse_cait_interrog": "1: %gra discourse, CAIT interrog.",
              "clausal_vs_none": "1: one clausal, other none", "clausal_vs_matrix_wh": "1: one clausal, other matrix wh",
              "nomaj_decl_vs_interrog": "2: decl. vs interrog., Qwen neither", "nomaj_three_way": "2: three-way split (prompt 1)",
              "qwen_overturns_agreed": "2: parsers agree, Qwen overturns", "majority_vote": "2: settled by majority",
              "nomaj_three_way_v2prompt": "3: three-way split (prompt 2)"}
    _rows = []
    for _stratum, _d in _dis.groupby("stratum", sort=False):
        _row = {"stratum (batch: kind)": _names.get(_stratum, _stratum), "judged": len(_d)}
        for _name in _order:
            _row[_name] = _cell(_dis_pol[_name][_d.index] == _d.H)
        _rows.append(_row)
    disagreement_scores = pd.DataFrame(_rows).sort_values("stratum (batch: kind)").set_index("stratum (batch: kind)")

    # human estimate of each verb's interrogative share, from the random items (no parser involved)
    _rows = []
    for _lemma in ("know", "think"):
        _h = _random[(_random.lemma == _lemma) & _random.H.isin(_C)].H
        _k, _n = int((_h == "interrogative").sum()), len(_h)
        _lo, _hi = aa.wilson(_k, _n)
        _rows.append({"lemma": _lemma, "coder judgments with a clausal complement": _n, "interrogative": _k,
                      "interrogative share": f"{_k / _n:.1%} [{max(_lo, 0):.1%}, {_hi:.1%}]"})
    human_shares = pd.DataFrame(_rows).set_index("lemma")

    # edit pool: tokens of the category an ablation edits, by how many sources agree
    _rows = []
    _q2 = _pp.token.map(qwen_tokens["Qwen (prompt 2)"])
    for _lemma, _cat, _need in (("know", "interrogative", "3: know interrog. → decl."), ("think", "declarative", "2: think decl. → interrog.")):
        _m = _pp.lemma == _lemma
        _both = _m & (_pp.category_gra == _cat) & (_pp.category_cait == _cat)
        _rows.append({"edited category": f"{_lemma} {_cat}",
                      "majority (prompt 2) says so": int((_m & (_maj == _cat)).sum()),
                      "both parsers say so": int(_both.sum()),
                      "only one parser, majority agrees": int((_m & (_maj == _cat) & ~_both).sum()),
                      "needed: option 1 (remove)": int(policy_ablation.loc["majority with Qwen (prompt 2)", "1: remove (each verb)"]),
                      "needed: relabel to the other verb's share (option 2 or 3)": int(policy_ablation.loc["majority with Qwen (prompt 2)", _need]),
                      "needed: both to 50%": int(policy_ablation.loc["majority with Qwen (prompt 2)", f"both to 50%: {_lemma}"]),
                      "precision when both parsers agree (random items)": _cell((_random.H == _cat)[(_random.lemma == _lemma) & (_random.category_gra == _cat) & (_random.category_cait == _cat)]),
                      "precision when only one parser says so": _cell((_random.H == _cat)[(_random.lemma == _lemma) & ((_random.category_gra == _cat) != (_random.category_cait == _cat))])})
    edit_pool = pd.DataFrame(_rows).set_index("edited category")

    _nm = _dis[_dis.stratum.isin(["nomaj_three_way", "nomaj_three_way_v2prompt", "nomaj_decl_vs_interrog"])]
    _q_for = _nm.stratum.map({"nomaj_three_way": "Qwen (prompt 1)", "nomaj_decl_vs_interrog": "Qwen (prompt 1)", "nomaj_three_way_v2prompt": "Qwen (prompt 2)"})
    _q_nm = pd.Series([_dis_pol[_q][_i] for _i, _q in _q_for.items()], index=_nm.index)
    no_majority_fallbacks = pd.Series({
        "CAIT": _cell(_dis_pol["CAIT"][_nm.index] == _nm.H), "%gra": _cell(_dis_pol["%gra"][_nm.index] == _nm.H),
        "Qwen (the prompt that split)": _cell(_q_nm == _nm.H), "verb's usual category": _cell(_nm.lemma.map(_verb_prior) == _nm.H),
        "other (no clausal complement)": _cell(_nm.H == "other"),
    }, name="right on judged no-majority items")

    _pct = lambda c: "{:.1%}" if "share" in c else "{:,.0f}"
    mo.vstack([
        mo.md(f"**Coders' own estimate** of each verb's interrogative share (random items, v1 and v2, unclear dropped; Wilson 95% CI):"),
        mo.ui.table(human_shares.reset_index(), selection=None, show_column_summaries=False),
        mo.md("**Random items** (the unbiased sample; v1 and v2 judgments): each label source against the coder, on declarative / interrogative / other."),
        mo.ui.table(random_scores.reset_index(), selection=None, show_column_summaries=False, wrapped_columns=["labels"]),
        mo.md("**Disagreement items**, by how they were picked (batch 1: parser disagreement types; batches 2 and 3: with Qwen as a third vote). "
              "Not a random sample: each row is accuracy within that kind of token only."),
        mo.ui.table(disagreement_scores.reset_index(), selection=None, show_column_summaries=False, page_size=20),
        mo.md("**Three-way splits in the corpus** (Qwen prompt 2): tokens where %gra and CAIT disagree and at least one says declarative or interrogative, "
              "and how many of them have no 2-of-3 majority. On exact categories most do, but on the clausal decision only the last two rows lack a majority; those go to CAIT."),
        mo.ui.table(three_way_counts.reset_index().rename(columns={"index": "tokens"}), selection=None, show_column_summaries=False),
        mo.md("**No majority: what to fall back on.** Judged items with no 2-of-3 majority (three-way splits so far), how often each fallback matches the coder:"),
        mo.ui.table(no_majority_fallbacks.reset_index().rename(columns={"index": "fallback"}), selection=None, show_column_summaries=False),
        mo.md(f"**Corpus counts under each policy** (every think/know token both parsers classified, {len(_pp):,}). "
              f"Majority with Qwen (prompt 2) has no 2-of-3 majority on {corpus_no_majority:,} tokens; those take CAIT's label."),
        policy_counts.style.format({c: _pct(c) for c in policy_counts.columns}),
        mo.md("**Uses each ablation changes under each policy** (`ch.ablation_options`, `ch.parallel_relabelling`):"),
        policy_ablation.style.format({c: ("{:.1%}" if "share" in c else "{:,.0f}") for c in policy_ablation.columns}),
        mo.md("**Edit pool**: how many tokens of each edited category there are, by agreement, against how many an ablation needs (majority policy, prompt 2), "
              "and how often the coder agrees with the category on random items."),
        mo.ui.table(edit_pool.reset_index(), selection=None, show_column_summaries=False, wrapped_columns=list(edit_pool.columns)),
    ])
    return (three_way_counts,)


@app.cell(hide_code=True)
def _(CACHE, np, plt, three_way_counts, utils):
    _t = three_way_counts.copy()
    _t.loc["clausal decision: no majority (goes to CAIT)"] = _t.loc[["clausal decision: three-way (decl., interrog., other)", "clausal decision: decl. vs interrog., Qwen neither"]].sum()
    _rows = {
        "parsers disagree, at least one clausal": "%gra ≠ CAIT, at least one\ndeclarative or interrogative",
        "exact categories: all three differ": "%gra, CAIT and Qwen all give\ndifferent categories",
        "clausal decision: no majority (goes to CAIT)": "no 2-of-3 majority on\ndecl. / interrog. / other",
        "clausal decision: three-way (decl., interrog., other)": "   three-way: decl., interrog., other",
        "clausal decision: decl. vs interrog., Qwen neither": "   decl. vs interrog., Qwen neither",
    }
    _t = _t.loc[list(_rows)]
    _colors = {"know": "#2a78d6", "think": "#eb6834"}
    _fig, _ax = plt.subplots(figsize=(9.5, 3.6))
    _y = np.arange(len(_t))
    _left = np.zeros(len(_t))
    for _lemma, _color in _colors.items():
        _ax.barh(_y, _t[_lemma], left=_left, height=0.6, color=_color, edgecolor="white", linewidth=2, label=_lemma)
        _left += _t[_lemma].to_numpy()
    for _yy, _total in zip(_y, _t.total):
        _ax.text(_total + _t.total.max() * 0.01, _yy, f"{_total:,}", va="center", fontsize=9, color="#0b0b0b")
    _ax.set_yticks(_y, [_rows[r] for r in _t.index], fontsize=9)
    _ax.invert_yaxis()
    _ax.set_xlim(0, _t.total.max() * 1.12)
    _ax.set_xlabel("think/know tokens (Qwen prompt 2)", color="#52514e")
    _ax.grid(axis="y", visible=False)
    _ax.grid(axis="x", color="#e4e3df")
    _ax.set_axisbelow(True)
    _ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{v:,.0f}"))
    for _side in ("top", "right"):
        _ax.spines[_side].set_visible(False)
    _ax.legend(frameon=False, loc="lower right", fontsize=9)
    _ax.set_title("Parser disagreements and how many lack a majority", loc="left", fontsize=10, color="#0b0b0b")
    _fig.tight_layout()
    utils.save_figure(_fig, str(CACHE / "figures" / "childes_no_majority.png"))
    _fig
    return


@app.cell(hide_code=True)
def _(
    CACHE,
    ROOT,
    aa,
    annotation_disagreement,
    annotation_pairs,
    annotation_scored,
    ch,
    mo,
    np,
    pd,
    plt,
    qwen_hillclimbed_missing,
    qwen_hillclimbed_split,
    think_know,
    utils,
):
    # every coder judgment (v1 and v2, random and disagreement-picked items, unclear dropped) against each label source
    _lab = pd.concat([annotation_scored.assign(pick="random"), annotation_disagreement.assign(pick="disagreement")], ignore_index=True)
    _key = pd.read_csv(ROOT / "annotation" / "data" / "items_key.csv")[["item", "id", "k"]]
    _lab = _lab.drop(columns=["id", "k"], errors="ignore").merge(_key, on="item").merge(
        think_know[["id", "lemma", "k", "category_gra", "category_cait", "category_qwen", "category", "vote"]], on=["id", "lemma", "k"])
    _inv = {v: k for k, v in ch.QWEN_TO_PARSER.items()}
    _C = ["declarative", "interrogative"]
    _cl = lambda s: s.where(s.isin(_C), "other")
    # majority pipelines, as ch.majority_verbs would label each judged token: a 2-of-3 vote of %gra, CAIT and a Qwen on the
    # clausal decision, taking the category of the parser that agrees with the vote (CAIT's when both do); with no
    # majority, `fallback` decides (ch.majority_vote: 'cait' takes CAIT's label, 'qwen' Qwen's). Only PIPELINES_SHOWN are
    # plotted; the others stay computed (and in the beta comparison) so they can be switched back on.
    _cait = _lab.category_cait.fillna(_lab.category_gra)


    def _majority(qwen, fallback):
        _vote, _how = ch.majority_vote(_lab.category_gra, _cait, qwen, fallback)
        _by_cait = _lab.category_cait.notna() & (_cl(_lab.category_cait.fillna("")) == _vote)
        # Qwen's own label is already on the set's scale, which _shared below leaves as it is
        return qwen.where(_how.eq("Qwen fallback"), _lab.category_cait.where(_by_cait, _lab.category_gra))


    _pipelines = {
        "majority, Qwen hill-climbed (Qwen fallback)": _majority(_lab.qwen_hc, "qwen"),
        "majority, Qwen hill-climbed (CAIT fallback)": _majority(_lab.qwen_hc, "cait"),
        "majority, Qwen prompt 2 (CAIT fallback; in the datasets)": _lab.category,
    }
    PIPELINES_SHOWN = ["majority, Qwen hill-climbed (Qwen fallback)"]
    for _name, _label in _pipelines.items():
        _lab[f"_{_name}"] = _label
    # parser-named sources, mapped to each set's scale; Qwen's labels (qwen, qwen_hc) are on that scale already
    _parsed = {**{_n: f"_{_n}" for _n in _pipelines}, "CAIT alone": "category_cait", "%gra alone": "category_gra"}
    _all_sources = {**{_n: f"_{_n}" for _n in _pipelines}, "Qwen hill-climbed alone": "qwen_hc", "Qwen prompt 2 alone": "qwen",
                    "CAIT alone": "category_cait", "%gra alone": "category_gra"}
    _sources = {_n: _c for _n, _c in _all_sources.items() if _n not in _pipelines or _n in PIPELINES_SHOWN}
    _colors = {"majority, Qwen hill-climbed (Qwen fallback)": "#1baf7a", "majority, Qwen hill-climbed (CAIT fallback)": "#0b6e4f",
               "majority, Qwen prompt 2 (CAIT fallback; in the datasets)": "#8fd9bb", "Qwen hill-climbed alone": "#eda100",
               "Qwen prompt 2 alone": "#f6d27a", "CAIT alone": "#eb6834", "%gra alone": "#2a78d6", "coder vs coder (IRR)": "#8a8986"}


    def _shared(s, st):
        s = s.replace(_inv)
        return s if st == "v2" else s.replace({"matrix_wh_question": "matrix_wh"}).replace(aa.TO_SHARED)


    for _name, _col in _all_sources.items():
        _lab[_name] = pd.concat([_shared(_lab.loc[_lab.set == _st, _col], _st) for _st in ("v1", "v2")]).reindex(_lab.index) if _name in _parsed else _lab[_col]
    _lab["controversial"] = _cl(_lab.category_gra) != _cl(_lab.category_cait)
    pipeline_judgments, pipeline_sources, pipeline_colors = _lab, list(_sources), _colors

    # inter-rater reliability in the same subsets: every item two coders labelled, each coder scored against the other
    _meta = _lab.drop_duplicates(["set", "item"])[["set", "item", "controversial", "vote"]]
    _pairs = annotation_pairs.merge(_meta, on=["set", "item"])
    _subset_masks = {"all judgments": lambda d: pd.Series(True, d.index), "non-controversial\n(%gra and CAIT agree)": lambda d: ~d.controversial,
                     "controversial\n(%gra and CAIT disagree)": lambda d: d.controversial,
                     "very controversial\n(no 2-of-3 majority: CAIT fallback)": lambda d: d.vote == "CAIT fallback"}
    _subsets = {_s: _lab[_m(_lab)] for _s, _m in _subset_masks.items()}
    _metrics = {"declarative / interrogative / other": _cl, "exact category": lambda s: s}


    def _kappa(said, truth, items):
        # Cohen's kappa with each item counted once: every judgment weighted by 1 / (its item's judgments), so the
        # observed agreement is the item-weighted accuracy and chance agreement comes from the item-weighted label shares
        _w = pd.Series(np.asarray(items)).map(pd.Series(np.asarray(items)).value_counts()).rdiv(1).to_numpy()
        _s, _t = np.asarray(said), np.asarray(truth)
        _po = (_w * (_s == _t)).sum() / _w.sum()
        _ps = pd.Series(_w).groupby(_s).sum() / _w.sum()
        _pt = pd.Series(_w).groupby(_t).sum() / _w.sum()
        _pe = (_ps * _pt.reindex(_ps.index, fill_value=0)).sum()
        return (_po - _pe) / (1 - _pe) if _pe < 1 else np.nan


    _rows = []
    for _metric, _f in _metrics.items():
        for _sub, _m in _subset_masks.items():
            _d = _lab[_m(_lab)]
            for _name in _sources:
                # each item counts once: a double-coded item the coders disagree on scores 0.5 for a source matching either
                _hits = _f(_d[_name].fillna("other")) == _f(_d.human)
                _acc, _k, _n = aa.item_mean(_hits, _d.item)
                _lo, _hi = aa.cluster_ci(_hits, _d.item)
                _rows.append({"metric": _metric, "judgments": _sub.replace("\n", " "), "_sub": _sub, "source": _name, "right": _k, "n": _n,
                              "items": _n, "accuracy": _acc, "lo": max(_lo, 0), "hi": _hi,
                              "kappa": _kappa(_f(_d[_name].fillna("other")), _f(_d.human), _d.item)})
            _p = _pairs[_m(_pairs)]
            _hits = _f(_p.human) == _f(_p.human_other)
            _acc, _k, _n = aa.item_mean(_hits, _p.item)
            _lo, _hi = aa.cluster_ci(_hits, _p.item)
            _rows.append({"metric": _metric, "judgments": _sub.replace("\n", " "), "_sub": _sub, "source": "coder vs coder (IRR)", "right": _k,
                          "n": _n, "items": _n, "accuracy": _acc, "lo": max(_lo, 0), "hi": _hi,
                          "kappa": _kappa(_f(_p.human), _f(_p.human_other), _p.item)})
    pipeline_accuracy = pd.DataFrame(_rows)

    _shown = [*_sources, "coder vs coder (IRR)"]
    _fig, _axes = plt.subplots(1, 2, figsize=(13, 7.2), sharey=True)
    _order = list(_subsets)
    _step = 0.82 / len(_shown)
    for _ax, _metric in zip(_axes, _metrics):
        for _j, _name in enumerate(_shown):
            _d = pipeline_accuracy[(pipeline_accuracy.metric == _metric) & (pipeline_accuracy.source == _name)].set_index("_sub").loc[_order]
            _y = np.arange(len(_order)) + (_j - (len(_shown) - 1) / 2) * _step
            _irr = _name.startswith("coder")
            _ax.hlines(_y, _d.lo, _d.hi, color=_colors[_name], linewidth=2, linestyles="dotted" if _irr else "solid")
            _ax.scatter(_d.accuracy, _y, s=56, color=_colors[_name], edgecolor="white", linewidth=2, zorder=3, label=_name, marker="D" if _irr else "o")
        _corpus = {_order[0]: len(think_know), _order[1]: int((think_know.vote == "parsers agree").sum()),
                   _order[2]: int(think_know.vote.isin(["majority", "CAIT fallback"]).sum()), _order[3]: int((think_know.vote == "CAIT fallback").sum())}
        _npairs = pipeline_accuracy[(pipeline_accuracy.source == "coder vs coder (IRR)") & (pipeline_accuracy.metric == _metric)].set_index("_sub")["items"]
        _ax.set_yticks(np.arange(len(_order)), [f"{_s}\n{_subsets[_s].item.nunique()} items · {_npairs[_s]} double-coded\n{_corpus[_s]:,} in corpus" for _s in _order], fontsize=9)
        _ax.set_xlim(0.2, 1.0)
        _ax.set_xlabel("accuracy, each item once (95% CI, item bootstrap)", color="#52514e")
        _ax.set_title(_metric, loc="left", fontsize=10, color="#0b0b0b")
        _ax.grid(axis="y", visible=False)
        _ax.grid(axis="x", color="#e4e3df")
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
    _axes[0].invert_yaxis()
    _fig.suptitle("Accuracy against the coders by how controversial the token is, with coder–coder agreement", x=0.01, ha="left", fontsize=11, color="#0b0b0b")
    _handles, _labels = _axes[0].get_legend_handles_labels()
    _fig.legend(_handles, _labels, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=4, fontsize=9)
    _fig.tight_layout(rect=(0, 0, 1, 0.91))
    utils.save_figure(_fig, str(CACHE / "figures" / "childes_pipeline_accuracy.png"))

    # held-out-coder agreement: on the double-coded items only, how often a source matches one of the coders (averaged
    # over which coder) next to how often a coder matches the other (IRR). Both are agreement with one coder who isn't
    # the source, on the same items, so they compare directly; the difference gets a paired item bootstrap.
    _dbl = set(zip(_pairs.set, _pairs.item))
    _ldd = _lab[[(_a, _b) in _dbl for _a, _b in zip(_lab.set, _lab.item)]].assign(_key=lambda d: d.set + ":" + d.item)
    _pdd = _pairs.assign(_key=lambda d: d.set + ":" + d.item)
    _rng = np.random.default_rng(0)
    _held = []
    for _sub, _m in _subset_masks.items():
        _d, _p = _ldd[_m(_ldd)], _pdd[_m(_pdd)]
        _irr_item = (_cl(_p.human) == _cl(_p.human_other)).groupby(_p._key).mean()
        _keys = _irr_item.index.to_numpy()
        _boot = _rng.integers(0, len(_keys), size=(2000, len(_keys)))
        _held.append({"_sub": _sub, "source": "coder vs coder (IRR)", "items": len(_keys), "agreement": _irr_item.mean(),
                      "lo": np.quantile(_irr_item.to_numpy()[_boot].mean(1), 0.025), "hi": np.quantile(_irr_item.to_numpy()[_boot].mean(1), 0.975),
                      "diff": np.nan, "diff_lo": np.nan, "diff_hi": np.nan, "ceiling": 1 - (1 - _irr_item).mean() / 2})
        for _name in _sources:
            _src_item = (_cl(_d[_name].fillna("other")) == _cl(_d.human)).groupby(_d._key).mean().reindex(_keys)
            _diff = (_src_item - _irr_item).to_numpy()
            _bd = _diff[_boot].mean(1)
            _bs = _src_item.to_numpy()[_boot].mean(1)
            _held.append({"_sub": _sub, "source": _name, "items": len(_keys), "agreement": _src_item.mean(), "lo": np.quantile(_bs, 0.025),
                          "hi": np.quantile(_bs, 0.975), "diff": _diff.mean(), "diff_lo": np.quantile(_bd, 0.025), "diff_hi": np.quantile(_bd, 0.975),
                          "ceiling": np.nan})
    heldout_agreement = pd.DataFrame(_held)
    _hfig, (_hax, _dax) = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
    _hstep = 0.82 / len(_shown)
    for _j, _name in enumerate(_shown):
        _d = heldout_agreement[heldout_agreement.source == _name].set_index("_sub").loc[_order]
        _y = np.arange(len(_order)) + (_j - (len(_shown) - 1) / 2) * _hstep
        _irr = _name.startswith("coder")
        _hax.hlines(_y, _d.lo, _d.hi, color=_colors[_name], linewidth=2, linestyles="dotted" if _irr else "solid")
        _hax.scatter(_d.agreement, _y, s=56, color=_colors[_name], edgecolor="white", linewidth=2, zorder=3, label=_name, marker="D" if _irr else "o")
        if not _irr:
            _dax.hlines(_y, _d.diff_lo, _d.diff_hi, color=_colors[_name], linewidth=2)
            _dax.scatter(_d["diff"], _y, s=56, color=_colors[_name], edgecolor="white", linewidth=2, zorder=3)
    _ceil = heldout_agreement[heldout_agreement.source == "coder vs coder (IRR)"].set_index("_sub").loc[_order, "ceiling"]
    _hax.scatter(_ceil, np.arange(len(_order)), marker="|", s=420, color="#0b0b0b", linewidth=1.5, zorder=4, label="ceiling (any rater: 1 − split share ÷ 2)")
    _ditems = heldout_agreement.drop_duplicates("_sub").set_index("_sub").loc[_order, "items"]
    _hax.set_yticks(np.arange(len(_order)), [f"{_s}\n{_ditems[_s]} double-coded items" for _s in _order], fontsize=9)
    _hax.set_xlim(0.2, 1.0)
    _hax.set_xlabel("agreement with one coder (95% CI, item bootstrap)", color="#52514e")
    _hax.set_title("source vs a coder, and coder vs the other coder", loc="left", fontsize=10, color="#0b0b0b")
    _dax.axvline(0, color="#52514e", linewidth=1)
    _dax.set_xlabel("source minus IRR, same items (95% CI, paired item bootstrap)", color="#52514e")
    _dax.set_title("difference from coder–coder agreement", loc="left", fontsize=10, color="#0b0b0b")
    for _ax in (_hax, _dax):
        _ax.grid(axis="y", visible=False)
        _ax.grid(axis="x", color="#e4e3df")
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
    _hax.invert_yaxis()
    _hfig.suptitle("Held-out-coder agreement on the double-coded items (declarative / interrogative / other)", x=0.01, ha="left", fontsize=11, color="#0b0b0b")
    _hh, _hl = _hax.get_legend_handles_labels()
    _hfig.legend(_hh, _hl, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=4, fontsize=9)
    _hfig.tight_layout(rect=(0, 0, 1, 0.89))
    utils.save_figure(_hfig, str(CACHE / "figures" / "childes_pipeline_heldout_coder.png"))

    # the hill-climbed prompt was chosen on the dev half of the items: the same table on the held-out test half only
    _test = _lab[_lab.item.map(qwen_hillclimbed_split).eq("test")]
    _test_rows = []
    for _sub, _m in _subset_masks.items():
        _d = _test[_m(_test)]
        for _name in _sources:
            _acc, _k, _n = aa.item_mean(_cl(_d[_name].fillna("other")) == _cl(_d.human), _d.item)
            _test_rows.append({"judgments": _sub.replace("\n", " "), "source": _name, "accuracy": f"{_acc:.3f} ({_k:g}/{_n})"})
    mo.vstack([
        _fig,
        mo.md("Every coder judgment so far (v1 and v2; random and disagreement-picked items; unclear dropped). *Controversial*: %gra and CAIT disagree "
              "on declarative / interrogative / other. Qwen prompt 2 is on the item where it labelled the annotation item, else on the corpus token; "
              f"Qwen hill-climbed on the item ({qwen_hillclimbed_missing} judgments of items judged after its run take prompt 2's). *Majority, Qwen hill-climbed "
              "(Qwen fallback)*: the 2-of-3 vote of %gra, CAIT and the hill-climbed Qwen, taking Qwen's label where there is no majority; so where the parsers "
              "disagree, Qwen's clausal decision always wins. Scored on the judged items only (the corpus hasn't been relabelled). The other majority "
              "pipelines (CAIT fallback with either Qwen; the datasets use prompt 2's) are computed in this cell and shown by adding them to `PIPELINES_SHOWN`. "
              "*Very controversial* is still where the prompt-2 vote has no majority (the corpus labels). "
              "*Coder vs coder*: on every item two coders labelled, each coder's label scored against the other's. "
              "**Each item counts once**: a source's score on an item is the share of its coders it matches, so on a double-coded item the coders "
              "disagree on, matching either coder scores 0.5; n is items. Intervals: bootstrap over items (Wilson on the number of items where every item scores 1)."),
        mo.md("Accuracy (right / items) and **κ**: Cohen's kappa for the same comparison, each item counted once (chance agreement from the "
              "item-weighted label shares of the source and the coders), so a source isn't rewarded for matching the most common label."),
        pipeline_accuracy.assign(accuracy=lambda d: d.accuracy.map("{:.3f}".format) + " (" + d.right.map("{:g}".format) + "/" + d.n.astype(str) + ")",
                                 κ=lambda d: d.kappa.map("{:.2f}".format))
        .pivot(index=["metric", "judgments"], columns="source", values=["accuracy", "κ"]).swaplevel(axis=1)[_shown],
        _hfig,
        mo.md("**Held-out-coder agreement**, on the double-coded items only. For a source: its label against each of the item's coders, "
              "averaged (so a split item scores 0.5). For coders: one coder against the other (IRR). Both measure agreement with one coder who "
              "isn't the source, on the same items. The ceiling marks a perfect rater, who still loses half of every split item; a new human "
              "coder would be expected to score about IRR, not the ceiling. Right panel: source minus IRR item by item, with a paired item bootstrap."),
        heldout_agreement.assign(judgments=lambda d: d._sub.str.replace("\n", " "))
        .assign(agreement=lambda d: d.agreement.map("{:.3f}".format) + " [" + d.lo.map("{:.3f}".format) + ", " + d.hi.map("{:.3f}".format) + "]",
                **{"minus IRR": lambda d: d["diff"].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}") + d.diff_lo.map(lambda v: "" if pd.isna(v) else f" [{v:+.3f}, ")
                   + d.diff_hi.map(lambda v: "" if pd.isna(v) else f"{v:+.3f}]")})
        .pivot(index="judgments", columns="source", values=["agreement", "minus IRR"]).swaplevel(axis=1)[_shown]
        .reindex([_s.replace("\n", " ") for _s in _order]),
        mo.md("**Held-out test half only** (items not used to choose the hill-climbed prompt; declarative / interrogative / other):"),
        pd.DataFrame(_test_rows).pivot(index="judgments", columns="source", values="accuracy").reindex([_s.replace("\n", " ") for _s in _order])[list(_sources)],
    ])
    return pipeline_colors, pipeline_judgments, pipeline_sources


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### *You know* items and the rest

    The same comparison, split by whether the highlighted verb is *you know* (the word before it is *you*:
    *you know what*, *you know where…*, *do you know…*, filler *you know*), and within those, *you know*
    directly followed by a clause with no *that*, wh-word, *if* or *whether*. The clause-initial rule
    (2026-12-13) changed how those should be labelled, and most coder labels on them predate it, so the
    sources are scored against labels made under the old scheme there.
    """)
    return


@app.cell(hide_code=True)
def _(
    CACHE,
    ROOT,
    aa,
    annotation_pairs,
    mo,
    np,
    pd,
    pipeline_colors,
    pipeline_judgments,
    pipeline_sources,
    plt,
    utils,
):
    import json as _json

    _items = {_it["item"]: _it for _it in _json.loads((ROOT / "annotation" / "data" / "items.json").read_text())}
    _COMP = {"that", "what", "where", "who", "whom", "whose", "which", "why", "how", "when", "if", "whether", "to", "about", "of"}


    def _you_know_kind(item):
        """'you know + clause' (no complementizer), 'other you know', or 'not you know' for an annotation item."""
        _it = _items.get(item)
        if _it is None or _it["lemma"] != "know" or _it["target"] == 0:
            return "not you know"
        _w, _t = [_x.lower() for _x in _it["words"]], _it["target"]
        if _w[_t - 1] != "you":
            return "not you know"
        _asked = _t >= 2 and _w[_t - 2] in {"do", "did", "don't", "didn't", "does"}
        _next = _w[_t + 1] if _t + 1 < len(_w) else ""
        return "you know + clause" if _next and _next not in _COMP and not _asked else "other you know"


    item_you_know = pd.Series({_i: _you_know_kind(_i) for _i in _items})
    _C = ["declarative", "interrogative"]
    _cl = lambda s: s.where(s.isin(_C), "other")
    _lab = pipeline_judgments.assign(you_know=lambda d: d.item.map(item_you_know))
    _pairs = annotation_pairs.merge(_lab.drop_duplicates(["set", "item"])[["set", "item", "controversial", "you_know"]], on=["set", "item"])
    _groups = {"all *you know*": lambda d: d.you_know != "not you know", "*you know* + clause\n(no that / wh / if)": lambda d: d.you_know == "you know + clause",
               "everything else": lambda d: d.you_know == "not you know"}
    _subsets = {"all": lambda d: pd.Series(True, d.index), "non-controversial": lambda d: ~d.controversial, "controversial": lambda d: d.controversial}
    _shown = [*pipeline_sources, "coder vs coder (IRR)"]
    _rows = []
    for _g, _gm in _groups.items():
        for _sub, _sm in _subsets.items():
            _d, _p = _lab[_gm(_lab) & _sm(_lab)], _pairs[_gm(_pairs) & _sm(_pairs)]
            for _name in _shown:
                _hits, _items_of = ((_cl(_p.human) == _cl(_p.human_other)), _p.item) if _name.startswith("coder") else ((_cl(_d[_name].fillna("other")) == _cl(_d.human)), _d.item)
                _v, _k, _n = aa.item_mean(_hits, _items_of)
                _lo, _hi = aa.cluster_ci(_hits, _items_of) if _n else (np.nan, np.nan)
                _rows.append({"group": _g, "judgments": _sub, "source": _name, "accuracy": _v, "lo": max(_lo, 0) if _n else np.nan, "hi": _hi, "k": _k, "n": _n})
    you_know_accuracy = pd.DataFrame(_rows)

    _fig, _axes = plt.subplots(1, len(_groups), figsize=(14, 5.6), sharey=True)
    _order = list(_subsets)
    _step = 0.82 / len(_shown)
    for _ax, _g in zip(_axes, _groups):
        for _j, _name in enumerate(_shown):
            _d = you_know_accuracy[(you_know_accuracy.group == _g) & (you_know_accuracy.source == _name)].set_index("judgments").loc[_order]
            _y = np.arange(len(_order)) + (_j - (len(_shown) - 1) / 2) * _step
            _irr = _name.startswith("coder")
            _ax.hlines(_y, _d.lo, _d.hi, color=pipeline_colors[_name], linewidth=2, linestyles="dotted" if _irr else "solid")
            _ax.scatter(_d.accuracy, _y, s=50, color=pipeline_colors[_name], edgecolor="white", linewidth=2, zorder=3, label=_name, marker="D" if _irr else "o")
        _n = you_know_accuracy[(you_know_accuracy.group == _g) & (you_know_accuracy.source == pipeline_sources[0])].set_index("judgments").n
        _ni = you_know_accuracy[(you_know_accuracy.group == _g) & (you_know_accuracy.source == "coder vs coder (IRR)")].set_index("judgments").n
        _ax.set_title(_g.replace("*", ""), loc="left", fontsize=10, color="#0b0b0b")
        _ax.set_yticks(np.arange(len(_order)), [f"{_s}\n{_n[_s]} items · {_ni[_s]} double-coded" for _s in _order], fontsize=9)
        _ax.tick_params(labelleft=True)
        _ax.set_xlim(0, 1.02)
        _ax.set_xlabel("decl. / interrog. / other, each item once", color="#52514e")
        _ax.grid(axis="y", visible=False)
        _ax.grid(axis="x", color="#e4e3df")
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
    _axes[0].invert_yaxis()
    _fig.suptitle("You know items and the rest (95% CI, item bootstrap)", x=0.01, ha="left", fontsize=11, color="#0b0b0b")
    _handles, _labels = _axes[0].get_legend_handles_labels()
    _fig.legend(_handles, _labels, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=6, fontsize=9)
    _fig.tight_layout(rect=(0, 0, 1, 0.88))
    utils.save_figure(_fig, str(CACHE / "figures" / "childes_pipeline_you_know.png"))
    mo.vstack([
        _fig,
        you_know_accuracy.assign(accuracy=lambda d: d.accuracy.map("{:.3f}".format) + " (" + d.k.map("{:g}".format) + "/" + d.n.astype(str) + ")",
                                 group=lambda d: d.group.str.replace("\n", " "))
        .pivot(index=["group", "judgments"], columns="source", values="accuracy")[_shown],
    ])
    return (item_you_know,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What the remaining errors are

    Where the shown pipeline loses accuracy (declarative / interrogative / other, each item once), by
    the first kind that fits each item: the coders disagree with each other (a source can't score more than
    0.5 there), a *you know* item, a v1 item (the first app had no *you know what* label, and coders
    put several such items under interrogative), *think* + an *if*/*when* clause, a fragment (cut off,
    *xxx*, or four words or fewer), a quoted thought (*she's thinking oh…*), a matrix or relative
    wh-construction (a wh-word before the verb), or something else. The kinds come from the words, not a
    hand check.
    """)
    return


@app.cell(hide_code=True)
def _(ROOT, item_you_know, mo, pd, pipeline_judgments, pipeline_sources):
    import json as _json
    import re as _re

    _items = {_it["item"]: _it for _it in _json.loads((ROOT / "annotation" / "data" / "items.json").read_text())}
    _C = ["declarative", "interrogative"]
    _cl = lambda s: s.where(s.isin(_C), "other")
    _src = pipeline_sources[0]
    _lab = pipeline_judgments.assign(hit=lambda d: _cl(d[_src].fillna("other")) == _cl(d.human))
    _per = _lab.groupby("item").agg(score=("hit", "mean"), set=("set", "first"), coders=("human", lambda s: " / ".join(s)),
                                   split=("human", lambda s: _cl(s).nunique() > 1), pipeline=(_src, "first"), lemma=("lemma", "first"),
                                   controversial=("controversial", "first"))
    _per = _per[_per.score < 1]


    def _kind(row):
        _it = _items.get(row.Index, {})
        _w, _t = [_x.lower() for _x in _it.get("words", [])], _it.get("target", 0)
        _text = " ".join(_w)
        if row.split:
            return "coders disagree"
        if item_you_know.get(row.Index, "not you know") != "not you know":
            return "you know"
        if row.set == "v1":
            return "v1 item"
        if row.lemma == "think" and any(_x in {"if", "when"} for _x in _w[_t + 1:_t + 4]):
            return "think + if/when"
        if "xxx" in _w or len(_w) - _t - 1 <= 3 or "interruption" in _it.get("type", "") or "trail" in _it.get("type", ""):
            return "fragment"
        if row.lemma == "think" and _re.search(r"\bthinking\b.*\b(oh|what|wow)\b", _text):
            return "quoted thought"
        if any(_x in {"what", "where", "who", "how", "why", "which"} for _x in _w[:_t]):
            return "wh-word before the verb"
        return "other"


    _per["kind"] = [_kind(_r) for _r in _per.itertuples()]
    _per["loss"] = 1 - _per.score
    _total_items = pipeline_judgments.item.nunique()
    error_kinds = (_per.groupby("kind").agg(items=("loss", "size"), loss=("loss", "sum"), controversial=("controversial", "sum"))
                   .assign(**{"accuracy lost": lambda d: d.loss / _total_items, "share of the loss": lambda d: d.loss / d.loss.sum()})
                   .sort_values("loss", ascending=False))
    _gloss = pd.read_csv(ROOT / "annotation" / "data" / "items_key.csv").set_index("item").gloss
    _examples = (_per.assign(gloss=_per.index.map(_gloss)).sort_values(["kind", "loss"], ascending=[True, False]).groupby("kind").head(6)
                 [["kind", "score", "coders", "pipeline", "gloss"]].rename(columns={"pipeline": _src}))
    mo.vstack([
        mo.md(f"**{_src}**: {len(_per)} of {_total_items} items not fully right, {_per.loss.sum():.1f} items' worth of accuracy "
              f"({_per.loss.sum() / _total_items:.3f})."),
        error_kinds.style.format({"loss": "{:.1f}", "accuracy lost": "{:.3f}", "share of the loss": "{:.0%}"}),
        mo.md("Examples, the worst first within each kind:"),
        mo.ui.table(_examples.reset_index(), selection=None, show_column_summaries=False, page_size=50),
    ])
    return


@app.cell(hide_code=True)
def _(
    CACHE,
    aa,
    annotation_pairs,
    mo,
    np,
    pd,
    pipeline_colors,
    pipeline_judgments,
    pipeline_sources,
    plt,
    think_know,
    utils,
):
    # only the judgments where the coder says declarative or interrogative, and per-category recall / precision / F1,
    # each item counted once (aa.item_mean, aa.item_f1); coder vs coder on the items two coders labelled, each
    # coder's label scored against the other's (so recall, precision and F1 are all the specific agreement)
    _C = ["declarative", "interrogative"]
    _cl = lambda s: s.where(s.isin(_C), "other")
    _lab = pipeline_judgments
    _masks = {"all judgments": lambda d: pd.Series(True, d.index), "non-controversial\n(%gra and CAIT agree)": lambda d: ~d.controversial,
              "controversial\n(%gra and CAIT disagree)": lambda d: d.controversial,
              "very controversial\n(no 2-of-3 majority: CAIT fallback)": lambda d: d.vote == "CAIT fallback"}
    _subsets = {_s: _lab[_m(_lab)] for _s, _m in _masks.items()}
    _pairs = annotation_pairs.merge(_lab.drop_duplicates(["set", "item"])[["set", "item", "controversial", "vote"]], on=["set", "item"])
    clausal_sources = [*pipeline_sources, "coder vs coder (IRR)"]

    _rows = []
    for _sub, _mask in _masks.items():
        _d, _p = _lab[_mask(_lab)], _pairs[_mask(_pairs)]
        for _name in clausal_sources:
            _h, _pred, _items = (_cl(_p.human), _cl(_p.human_other), _p.item) if _name.startswith("coder") else (_cl(_d.human), _cl(_d[_name].fillna("other")), _d.item)
            # accuracy on the judgments the coder calls clausal
            _m = _h.isin(_C)
            _v, _k, _n = aa.item_mean((_pred == _h)[_m], _items[_m])
            _lo, _hi = aa.cluster_ci((_pred == _h)[_m], _items[_m])
            _rows.append({"judgments": _sub, "source": _name, "measure": "accuracy", "category": "declarative or interrogative",
                          "value": _v, "lo": max(_lo, 0), "hi": _hi, "k": _k, "n": _n})
            for _cat in _C:
                for _measure, _hits in (("recall", (_pred == _cat)[_h == _cat]), ("precision", (_h == _cat)[_pred == _cat])):
                    _v, _k, _n = aa.item_mean(_hits, _items[_hits.index])
                    _lo, _hi = aa.cluster_ci(_hits, _items[_hits.index]) if _n else (np.nan, np.nan)
                    _rows.append({"judgments": _sub, "source": _name, "measure": _measure, "category": _cat,
                                  "value": _v, "lo": max(_lo, 0), "hi": _hi, "k": _k, "n": _n})
                _f, _lo, _hi = aa.item_f1(_pred == _cat, _h == _cat, _items)
                _rows.append({"judgments": _sub, "source": _name, "measure": "F1", "category": _cat, "value": _f, "lo": _lo, "hi": _hi,
                              "k": np.nan, "n": _items[(_pred == _cat) | (_h == _cat)].nunique()})
    clausal_prf = pd.DataFrame(_rows)

    # how many of each kind of token the coders labelled (decl. or interrog. by the coder), and how many the corpus has
    # corpus: think/know tokens the final pipeline labels declarative or interrogative
    _pipe = think_know[think_know.category.isin(_C)]
    _corpus = {"all judgments": len(_pipe), "non-controversial\n(%gra and CAIT agree)": int((_pipe.vote == "parsers agree").sum()),
               "controversial\n(%gra and CAIT disagree)": int(_pipe.vote.isin(["majority", "CAIT fallback"]).sum()),
               "very controversial\n(no 2-of-3 majority: CAIT fallback)": int((_pipe.vote == "CAIT fallback").sum())}
    _judged = {_s: _d[_cl(_d.human).isin(_C)].item.nunique() for _s, _d in _subsets.items()}
    _order = list(_subsets)
    _panels = [("accuracy", "declarative or interrogative", "accuracy: coder says decl. or interrog.,\nsource gives the same label"), ("F1", "declarative", "declarative F1"), ("F1", "interrogative", "interrogative F1")]
    _fig, _axes = plt.subplots(1, len(_panels), figsize=(13, 6.6), sharey=True)
    for _ax, (_measure, _cat, _title) in zip(_axes, _panels):
        for _j, _name in enumerate(clausal_sources):
            _d = clausal_prf[(clausal_prf.measure == _measure) & (clausal_prf.category == _cat) & (clausal_prf.source == _name)].set_index("judgments").loc[_order]
            _y = np.arange(len(_order)) + (_j - (len(clausal_sources) - 1) / 2) * (0.82 / len(clausal_sources))
            _irr = _name.startswith("coder")
            _ax.hlines(_y, _d.lo, _d.hi, color=pipeline_colors[_name], linewidth=2, linestyles="dotted" if _irr else "solid")
            _ax.scatter(_d.value, _y, s=56, color=pipeline_colors[_name], edgecolor="white", linewidth=2, zorder=3, label=_name, marker="D" if _irr else "o")
        _ax.set_title(_title, loc="left", fontsize=10, color="#0b0b0b")
        _ax.set_xlim(0, 1.02)
        _ax.grid(axis="y", visible=False)
        _ax.grid(axis="x", color="#e4e3df")
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
    _names = {"all judgments": "all", "non-controversial\n(%gra and CAIT agree)": "non-controversial\n(%gra and CAIT agree)", "controversial\n(%gra and CAIT disagree)": "controversial\n(%gra and CAIT disagree)",
              "very controversial\n(no 2-of-3 majority: CAIT fallback)": "very controversial\n(no 2-of-3 majority: CAIT fallback)"}
    _axes[0].set_yticks(np.arange(len(_order)), [f"{_names[_s]}\n{_judged[_s]} items · {_corpus[_s]:,} decl./interrog. in corpus" for _s in _order], fontsize=9)
    _axes[0].invert_yaxis()
    _fig.suptitle("Tokens the coder calls declarative or interrogative: accuracy and F1 (95% CI, bootstrap over items)", x=0.01, ha="left", fontsize=11, color="#0b0b0b")
    _handles, _labels = _axes[0].get_legend_handles_labels()
    _fig.legend(_handles, _labels, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=6, fontsize=9)
    _fig.tight_layout(rect=(0, 0, 1, 0.9))
    utils.save_figure(_fig, str(CACHE / "figures" / "childes_pipeline_clausal_prf.png"))
    _show = clausal_prf[clausal_prf.measure.isin(["accuracy", "F1"])].assign(
        judgments=lambda d: d.judgments.str.replace("\n", " "),
        measure=lambda d: np.where(d.measure == "accuracy", "accuracy", d.category + " F1"),
        value=lambda d: d.value.map("{:.3f}".format))
    mo.vstack([
        _fig,
        mo.md("Items the coder labels declarative or interrogative, each item counted once (on a double-coded item the coders disagree on, matching either scores 0.5; "
              "F1 weights each judgment by 1 / its item's judgments). *In corpus*: think/know tokens of that kind the new pipeline labels declarative or interrogative "
              "(controversial: %gra and CAIT disagree on declarative / interrogative / other). *Coder vs coder*: on items two coders labelled, one coder's label "
              "scored against the other's, so recall, precision and F1 are each the specific agreement. Intervals: bootstrap over items."),
        _show.pivot_table(index=["measure", "judgments"], columns="source", values="value", aggfunc="first")[clausal_sources],
    ])
    return clausal_prf, clausal_sources


@app.cell(hide_code=True)
def _(
    CACHE,
    clausal_prf,
    clausal_sources,
    mo,
    np,
    pipeline_colors,
    pipeline_judgments,
    plt,
    think_know,
    utils,
):
    # the declarative/interrogative plot with recall in place of F1: of the tokens the coder gives a category, the share each source gives it too
    _C = ["declarative", "interrogative"]
    _cl = lambda s: s.where(s.isin(_C), "other")
    _order = list(dict.fromkeys(clausal_prf.judgments))
    _lab = pipeline_judgments
    _judged = {_s: _d[_cl(_d.human).isin(_C)].item.nunique() for _s, _d in {
        _order[0]: _lab, _order[1]: _lab[~_lab.controversial], _order[2]: _lab[_lab.controversial], _order[3]: _lab[_lab.vote == "CAIT fallback"]}.items()}
    _pipe = think_know[think_know.category.isin(_C)]
    _corpus = {_order[0]: len(_pipe), _order[1]: int((_pipe.vote == "parsers agree").sum()),
               _order[2]: int(_pipe.vote.isin(["majority", "CAIT fallback"]).sum()), _order[3]: int((_pipe.vote == "CAIT fallback").sum())}
    _panels = [("accuracy", "declarative or interrogative", "accuracy: coder says decl. or interrog.,\nsource gives the same label"), ("recall", "declarative", "declarative recall"), ("recall", "interrogative", "interrogative recall")]
    _fig, _axes = plt.subplots(1, len(_panels), figsize=(13, 6.6), sharey=True)
    for _ax, (_measure, _cat, _title) in zip(_axes, _panels):
        for _j, _name in enumerate(clausal_sources):
            _d = clausal_prf[(clausal_prf.measure == _measure) & (clausal_prf.category == _cat) & (clausal_prf.source == _name)].set_index("judgments").loc[_order]
            _y = np.arange(len(_order)) + (_j - (len(clausal_sources) - 1) / 2) * (0.82 / len(clausal_sources))
            _irr = _name.startswith("coder")
            _ax.hlines(_y, _d.lo, _d.hi, color=pipeline_colors[_name], linewidth=2, linestyles="dotted" if _irr else "solid")
            _ax.scatter(_d.value, _y, s=56, color=pipeline_colors[_name], edgecolor="white", linewidth=2, zorder=3, label=_name, marker="D" if _irr else "o")
        _ax.set_title(_title, loc="left", fontsize=10, color="#0b0b0b")
        _ax.set_xlim(0, 1.02)
        _ax.grid(axis="y", visible=False)
        _ax.grid(axis="x", color="#e4e3df")
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
    _axes[0].set_yticks(np.arange(len(_order)), [f"{_s}\n{_judged[_s]} items · {_corpus[_s]:,} decl./interrog. in corpus" for _s in _order], fontsize=9)
    _axes[0].invert_yaxis()
    _fig.suptitle("Tokens the coder calls declarative or interrogative: accuracy and recall (95% CI, bootstrap over items)", x=0.01, ha="left", fontsize=11, color="#0b0b0b")
    _handles, _labels = _axes[0].get_legend_handles_labels()
    _fig.legend(_handles, _labels, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=6, fontsize=9)
    _fig.tight_layout(rect=(0, 0, 1, 0.9))
    utils.save_figure(_fig, str(CACHE / "figures" / "childes_pipeline_clausal_recall.png"))
    _show = clausal_prf[clausal_prf.measure.isin(["accuracy", "recall"])].assign(
        judgments=lambda d: d.judgments.str.replace("\n", " "),
        measure=lambda d: np.where(d.measure == "accuracy", "accuracy", d.category + " recall"),
        value=lambda d: d.value.map("{:.3f}".format) + " (" + d.k.fillna(0).map("{:g}".format) + "/" + d.n.astype(str) + ")")
    mo.vstack([_fig, _show.pivot_table(index=["measure", "judgments"], columns="source", values="value", aggfunc="first")[clausal_sources]])
    return


@app.cell(hide_code=True)
def _(
    CACHE,
    clausal_prf,
    clausal_sources,
    mo,
    np,
    pipeline_colors,
    pipeline_judgments,
    plt,
    think_know,
    utils,
):
    # the declarative/interrogative plot with precision in place of F1: of the tokens a source gives a category (out of every judgment in the row), the share the coder gives it too
    _C = ["declarative", "interrogative"]
    _cl = lambda s: s.where(s.isin(_C), "other")
    _order = list(dict.fromkeys(clausal_prf.judgments))
    _lab = pipeline_judgments
    _rowsets = {
        _order[0]: _lab, _order[1]: _lab[~_lab.controversial], _order[2]: _lab[_lab.controversial], _order[3]: _lab[_lab.vote == "CAIT fallback"]}
    _judged = {_s: _d[_cl(_d.human).isin(_C)].item.nunique() for _s, _d in _rowsets.items()}
    _pipe = think_know[think_know.category.isin(_C)]
    _corpus = {_order[0]: len(_pipe), _order[1]: int((_pipe.vote == "parsers agree").sum()),
               _order[2]: int(_pipe.vote.isin(["majority", "CAIT fallback"]).sum()), _order[3]: int((_pipe.vote == "CAIT fallback").sum())}
    _panels = [("accuracy", "declarative or interrogative", "accuracy: coder says decl. or interrog.,\nsource gives the same label"), ("precision", "declarative", "declarative precision"), ("precision", "interrogative", "interrogative precision")]
    _fig, _axes = plt.subplots(1, len(_panels), figsize=(13, 6.6), sharey=True)
    for _ax, (_measure, _cat, _title) in zip(_axes, _panels):
        for _j, _name in enumerate(clausal_sources):
            _d = clausal_prf[(clausal_prf.measure == _measure) & (clausal_prf.category == _cat) & (clausal_prf.source == _name)].set_index("judgments").loc[_order]
            _y = np.arange(len(_order)) + (_j - (len(clausal_sources) - 1) / 2) * (0.82 / len(clausal_sources))
            _irr = _name.startswith("coder")
            _ax.hlines(_y, _d.lo, _d.hi, color=pipeline_colors[_name], linewidth=2, linestyles="dotted" if _irr else "solid")
            _ax.scatter(_d.value, _y, s=56, color=pipeline_colors[_name], edgecolor="white", linewidth=2, zorder=3, label=_name, marker="D" if _irr else "o")
        _ax.set_title(_title, loc="left", fontsize=10, color="#0b0b0b")
        _ax.set_xlim(0, 1.02)
        _ax.grid(axis="y", visible=False)
        _ax.grid(axis="x", color="#e4e3df")
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
    _axes[0].set_yticks(np.arange(len(_order)), [f"{_s}\n{_rowsets[_s].item.nunique()} items ({_judged[_s]} decl./interrog.) · {_corpus[_s]:,} decl./interrog. in corpus" for _s in _order], fontsize=9)
    _axes[0].invert_yaxis()
    _fig.suptitle("Tokens the coder calls declarative or interrogative: accuracy and precision (95% CI, bootstrap over items)", x=0.01, ha="left", fontsize=11, color="#0b0b0b")
    _handles, _labels = _axes[0].get_legend_handles_labels()
    _fig.legend(_handles, _labels, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=6, fontsize=9)
    _fig.tight_layout(rect=(0, 0, 1, 0.9))
    utils.save_figure(_fig, str(CACHE / "figures" / "childes_pipeline_clausal_precision.png"))
    _show = clausal_prf[clausal_prf.measure.isin(["accuracy", "precision"])].assign(
        judgments=lambda d: d.judgments.str.replace("\n", " "),
        measure=lambda d: np.where(d.measure == "accuracy", "accuracy", d.category + " precision"),
        value=lambda d: d.value.map("{:.3f}".format) + " (" + d.k.fillna(0).map("{:g}".format) + "/" + d.n.astype(str) + ")")
    mo.vstack([_fig, mo.md("Accuracy (left): of the items the coder labels declarative or interrogative, the share where the source gives the same label, i.e. recall over both categories. "
              "Precision: of the items in the row the source labels that category, the share the coder agrees. Each item counts once."), _show.pivot_table(index=["measure", "judgments"], columns="source", values="value", aggfunc="first")[clausal_sources]])
    return


@app.cell(hide_code=True)
def _(CACHE, aa, mo, np, pd, pipeline_judgments, plt, think_know, utils):
    # BETA: the majority pipeline with one heuristic on top. On a declarative/interrogative conflict between %gra and
    # CAIT, the verb's usual category wins (know interrogative, think declarative) instead of the vote. Not used anywhere
    # else in the notebook or the datasets; the rule was chosen from the batch 1 disagreement items it is scored on here.
    _C = ["declarative", "interrogative"]
    _cl = lambda s: s.where(s.isin(_C), "other")
    _prior = {"know": "interrogative", "think": "declarative"}


    def beta_label(gra, cait, majority, lemma):
        """Clausal decision of the beta pipeline: the majority vote, except the verb's usual category on a %gra/CAIT
        declarative vs interrogative conflict."""
        _conflict = gra.isin(_C) & cait.isin(_C) & (gra != cait)
        return _cl(majority).where(~_conflict, lemma.map(_prior))


    _d = pipeline_judgments.assign(H=lambda d: _cl(d.human))
    _beta_sources = {"%gra alone": _cl(_d.category_gra), "CAIT alone": _cl(_d.category_cait), "Qwen prompt 2 alone": _cl(_d["Qwen prompt 2 alone"].fillna("other")),
                     "Qwen hill-climbed alone": _cl(_d["Qwen hill-climbed alone"].fillna("other")), "majority (current)": _cl(_d.category),
                     "majority, Qwen hill-climbed (Qwen fallback)": _cl(_d["majority, Qwen hill-climbed (Qwen fallback)"]),
                     "majority + verb rule (beta)": beta_label(_d.category_gra, _d.category_cait, _d.category, _d.lemma)}
    _beta_colors = dict(zip(_beta_sources, ["#2a78d6", "#eb6834", "#f6d27a", "#eda100", "#1baf7a", "#0b6e4f", "#e87ba4"]))
    _conflict = _d.category_gra.isin(_C) & _d.category_cait.isin(_C) & (_d.category_gra != _d.category_cait)
    _subsets = {"all": _d, "non-controversial\n(%gra and CAIT agree)": _d[~_d.controversial], "controversial\n(%gra and CAIT disagree)": _d[_d.controversial],
                "decl. vs interrog. conflict\n(%gra and CAIT)": _d[_conflict], "very controversial\n(no 2-of-3 majority)": _d[_d.vote == "CAIT fallback"]}
    _tk_beta = beta_label(think_know.category_gra, think_know.category_cait.fillna(think_know.category_gra), think_know.category, think_know.lemma)
    _tk_conflict = think_know.category_gra.isin(_C) & think_know.category_cait.isin(_C) & (think_know.category_gra != think_know.category_cait)
    _corpus = {"all": len(think_know), "non-controversial\n(%gra and CAIT agree)": int((think_know.vote == "parsers agree").sum()),
               "controversial\n(%gra and CAIT disagree)": int(think_know.vote.isin(["majority", "CAIT fallback"]).sum()),
               "decl. vs interrog. conflict\n(%gra and CAIT)": int(_tk_conflict.sum()), "very controversial\n(no 2-of-3 majority)": int((think_know.vote == "CAIT fallback").sum())}
    _rows = []
    for _sub, _x in _subsets.items():
        # each item counts once (aa.item_mean, aa.item_f1)
        for _name, _pred in _beta_sources.items():
            _p, _h = _pred[_x.index], _x.H
            _v, _k, _n = aa.item_mean(_p == _h, _x.item)
            _lo, _hi = aa.cluster_ci(_p == _h, _x.item)
            _rows.append({"judgments": _sub, "source": _name, "measure": "accuracy", "value": _v, "lo": max(_lo, 0), "hi": _hi, "k": _k, "n": _n})
            for _cat in _C:
                _f, _lo, _hi = aa.item_f1(_p == _cat, _h == _cat, _x.item)
                _rows.append({"judgments": _sub, "source": _name, "measure": f"{_cat} F1", "value": _f, "lo": _lo, "hi": _hi, "k": np.nan, "n": _n})
    beta_scores = pd.DataFrame(_rows)

    _order = list(_subsets)
    _fig, _axes = plt.subplots(1, 3, figsize=(14, 7.6), sharey=True)
    for _ax, _measure in zip(_axes, ["accuracy", "declarative F1", "interrogative F1"]):
        for _j, _name in enumerate(_beta_sources):
            _s = beta_scores[(beta_scores.measure == _measure) & (beta_scores.source == _name)].set_index("judgments").loc[_order]
            _y = np.arange(len(_order)) + (_j - (len(_beta_sources) - 1) / 2) * (0.84 / len(_beta_sources))
            _ax.hlines(_y, _s.lo, _s.hi, color=_beta_colors[_name], linewidth=2)
            _ax.scatter(_s.value, _y, s=50, color=_beta_colors[_name], edgecolor="white", linewidth=2, zorder=3, label=_name)
        _ax.set_title(_measure + (" (decl. / interrog. / other)" if _measure == "accuracy" else ""), loc="left", fontsize=10, color="#0b0b0b")
        _ax.set_xlim(0, 1.02)
        _ax.grid(axis="y", visible=False)
        _ax.grid(axis="x", color="#e4e3df")
        _ax.set_axisbelow(True)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
    _axes[0].set_yticks(np.arange(len(_order)), [f"{_s}\n{_subsets[_s].item.nunique()} items · {_corpus[_s]:,} in corpus" for _s in _order], fontsize=9)
    _axes[0].invert_yaxis()
    _fig.suptitle("BETA: majority vote + verb rule on declarative/interrogative conflicts (95% CI, bootstrap over items)", x=0.01, ha="left", fontsize=11, color="#0b0b0b")
    _handles, _labels = _axes[0].get_legend_handles_labels()
    _fig.legend(_handles, _labels, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=4, fontsize=9)
    _fig.tight_layout(rect=(0, 0, 1, 0.91))
    utils.save_figure(_fig, str(CACHE / "figures" / "childes_pipeline_beta.png"))
    _moved = int((_tk_beta != _cl(think_know.category)).sum())
    _shares = {_l: (_tk_beta[think_know.lemma == _l] == "interrogative").sum() / _tk_beta[think_know.lemma == _l].isin(_C).sum() for _l in ("know", "think")}
    mo.vstack([
        _fig,
        mo.md(f"**Beta, not adopted.** Every coder judgment (unclear dropped), scored on declarative / interrogative / other. The verb rule changes "
              f"{_moved} corpus tokens relative to the current majority labels (know {_shares['know']:.2%}, think {_shares['think']:.2%} interrogative). "
              "It was chosen from the batch 1 disagreement items, which are part of what it is scored on, so its gain on conflicts is partly in-sample."),
        beta_scores.assign(value=lambda d: d.value.map("{:.3f}".format) + np.where(d.k.notna(), " (" + d.k.fillna(0).map("{:g}".format) + "/" + d.n.astype(str) + ")", ""),
                           judgments=lambda d: d.judgments.str.replace("\n", " "))
        .pivot_table(index=["measure", "judgments"], columns="source", values="value", aggfunc="first")[list(_beta_sources)],
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Reading these** (labels as of 2026-12-07; coder pp, plus tsepuri on v2 and both v1 coders on the random items):

    - **On the random sample, every source is about equally good.** The clausal decision is right for
      0.94–0.95 of 359 judgments under %gra, CAIT, union and majority; Qwen on its own gets 0.91–0.92.
      The parsers disagree on a clausal label for only about 7% of tokens (16.6k of 245k), so how
      disagreements are settled barely moves overall accuracy. The coders' own estimate of the shares,
      with no parser involved, is know 61% interrogative [48%, 72%] and think 0 of 139 [0%, 2.7%]. All
      the policies agree with that (know 66–70%, think 0.9–1.0%).
    - **On the disagreements, majority vote beats either parser alone.** In every kind of disagreement but
      one (5 items), majority is about as good as the better parser, or better. Union does as well on the batch 1
      conflicts, but worse on the three-way splits (0.25–0.44 vs 0.50–0.58). These rows aren't random
      samples. Batches 2 and 3 were picked with Qwen's labels, and each three-way stratum was picked
      where *that* prompt disagreed with both parsers, which is why Qwen does badly on its own stratum.
    - **With no majority, fall back on CAIT** (adopted for every no-majority token) for three-way splits (right on 29 of 54, against 16 for the
      verb's usual category and 10 for %gra). The coder often said there's no clausal complement (25 of
      54). Many of these are run-ons the coder read as two sentences (*I don't know did we ever find that
      Peter*). Whether an inverted question after the verb counts as embedded is still an open convention
      (about 235 corpus tokens).
    - **Prompt 1 vs prompt 2 makes almost no difference** to these numbers: 2 judgments on the random
      items, and at most about 260 tokens in any corpus count (know interrogatives).

    **Choices for the ablation**

    1. **Which labels set the counts.** The policy shifts each manipulation's size by under 20%
       (option 1 removes 19.8k–23.3k per verb, option 2 relabels 55k–57k, option 3 39k–41k, and the common
       share for even relabelling is 28–29%), not the design. *Recommendation:* majority with Qwen
       (prompt 2). It is tied for best on the random sample and best on the disagreements. %gra alone, which
       the current datasets use, is a defensible simpler choice.
    2. **Which tokens to edit or remove.** This matters more than the counts. On random items, tokens both
       parsers put in the edited category are right 33/33 (know interrogative) and 127/129 (think
       declarative). Tokens only one parser puts there are right 3/4 and 7/11. *Recommendation:* edit only
       tokens both parsers agree on. That pool covers option 1 and both-to-50% many times over, and option 2
       (57k of 79k think declaratives). Option 3 needs 40.3k know interrogatives, but only 38.8k are agreed,
       so either stop at 38.8k (know ends at about 3.5% interrogative instead of think's 0.9%) or take the
       remaining 1.5k from the majority-only tokens.
    3. **Inverted questions after the verb** (*I don't know is that big car*): two sentences (embedded None,
       as the coder and CAIT have it) or an embedded question (as %gra and Qwen have it). This needs a
       guideline decision. It moves about 160 know tokens, under 0.5% of know's clausal count.
    4. **Still to come from the coders.** Batch 2's other strata (declarative vs interrogative with Qwen
       neither; agreed parser labels that Qwen overturns; random disagreements the majority settles) will
       give the majority's accuracy on disagreements directly, and test whether the agreed pool is as
       clean as the random items suggest.

    **Adopted (2026-12-07):** majority with Qwen (prompt 2), CAIT with no majority, for the notebook's
    think/know labels and for every dataset in `cache/ablations/*_majority_seed0` (`--parser majority`, now
    the default). Edits still draw from every token with the label, not only the ones both parsers agree on.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Browse mental-verb tokens

    Every mental-verb token, with its %gra and CAIT classifications side by side, and for think/know
    Qwen's label (where it labelled the token: every parser disagreement with a clausal label, plus
    the agreement sample) and the **majority** label the notebook uses, with how it was decided
    (`vote`: parsers agree, majority, CAIT fallback, %gra only). Rows with no 2-of-3 majority on the
    clausal decision are purple, other %gra/CAIT disagreements red, and rows only one parser has
    (e.g. %gra skipped an unparsed utterance) yellow.

    **Clausal disagreement** filters think/know tokens by how the vote went on declarative /
    interrogative / other: *settled by Qwen*, *no majority: three-way split*, *no majority: decl. vs
    interrog., Qwen neither*, *parsers agree (clausal)*, or *any clausal disagreement* for all
    but the last. *parsers* still filters on %gra vs CAIT's exact categories. Filters left empty match
    everything. A random sample of the matches is shown, with the context turns from the same
    transcript (speaker codes as in the transcript, the token's own turn in brackets). Select a row to
    see both parse trees and its full context.
    """)
    return


@app.cell
def _(cait_verbs, gra_verbs, np, think_know, utterances):
    _k = lambda v: v.assign(k=v.groupby(["id", "lemma"]).cumcount())[["id", "lemma", "k", "form", "category", "detail", "polar"]]
    browse = _k(gra_verbs).merge(_k(cait_verbs), on=["id", "lemma", "k"], how="outer", suffixes=("_gra", "_cait"))
    browse["form"] = browse.form_gra.fillna(browse.form_cait)
    browse["match"] = np.select(
        [browse.category_cait.isna(), browse.category_gra.isna(), browse.category_gra == browse.category_cait],
        ["%gra only", "CAIT only", "agree"], "disagree",
    )
    # think/know: Qwen's label (where it labelled the token) and the majority label the notebook uses
    browse = browse.merge(think_know[["id", "lemma", "k", "category_qwen", "category", "vote"]].rename(columns={"category": "category_majority"}),
                          on=["id", "lemma", "k"], how="left")
    _C = ["declarative", "interrogative"]
    _clausal = lambda s: s.where(s.isin(_C), "other")
    _g, _c, _q = _clausal(browse.category_gra.fillna("")), _clausal(browse.category_cait.fillna("")), _clausal(browse.category_qwen.fillna(""))
    _has_q = browse.category_qwen.notna()
    browse["disagreement"] = np.select(
        [browse.match.isin(["%gra only", "CAIT only"]),
         _g == _c,
         _has_q & (_q != _g) & (_q != _c) & _g.isin(_C) & _c.isin(_C),
         _has_q & (_q != _g) & (_q != _c),
         _has_q & ((_q == _g) | (_q == _c)),
         ],
        ["one parser only", "parsers agree (clausal)", "no majority: decl. vs interrog., Qwen neither", "no majority: three-way split",
         "settled by Qwen"],
        "parsers disagree, no Qwen label",
    )
    browse = browse.merge(utterances[["id", "gloss", "type", "speaker_code", "speaker_role", "corpus_name", "collection_name", "target_child_age", "transcript_id", "utterance_order"]], on="id")
    browse["age_years"] = (browse.target_child_age / 365.25).round(1)
    return (browse,)


@app.cell
def _(browse, ch, mo):
    _categories = list(ch.CATEGORIES)
    browse_lemma = mo.ui.multiselect(sorted(ch.TARGET_FORMS), value=["think", "know"], label="verb")
    browse_gra = mo.ui.multiselect(_categories, label="%gra category")
    browse_cait = mo.ui.multiselect(_categories, label="CAIT category")
    browse_qwen = mo.ui.multiselect(sorted(browse.category_qwen.dropna().unique()), label="Qwen category")
    browse_majority = mo.ui.multiselect(_categories, label="majority category (think/know)")
    browse_disagreement = mo.ui.dropdown(["any", "any clausal disagreement", *sorted(browse.disagreement.unique())], value="any", label="clausal disagreement (think/know)")
    browse_match = mo.ui.dropdown(["any", "disagree", "agree", "%gra only", "CAIT only"], value="any", label="parsers")
    browse_polar = mo.ui.dropdown(["any", "polar", "not polar"], value="any", label="polar question (%gra)")
    browse_role = mo.ui.multiselect(browse.speaker_role.value_counts().index.tolist(), label="speaker role")
    browse_corpus = mo.ui.multiselect(sorted(browse.corpus_name.dropna().unique()), label="corpus")
    browse_collection = mo.ui.multiselect(sorted(browse.collection_name.dropna().unique()), label="collection")
    browse_age = mo.ui.range_slider(0, 12, step=0.5, value=[0, 12], label="target-child age (years; 12 = 12+)", show_value=True)
    browse_search = mo.ui.text(placeholder="regex, e.g. ^do you", label="utterance matches")
    browse_window = mo.ui.slider(0, 10, value=2, label="context turns either side", show_value=True)
    browse_n = mo.ui.slider(10, 500, step=10, value=100, label="rows shown", show_value=True)
    browse_seed = mo.ui.number(0, 1_000_000, value=0, label="sample seed")
    mo.vstack([
        mo.hstack([browse_lemma, browse_gra, browse_cait, browse_qwen, browse_majority], wrap=True, justify="start"),
        mo.hstack([browse_disagreement, browse_match, browse_polar], wrap=True, justify="start"),
        mo.hstack([browse_role, browse_corpus, browse_collection, browse_age], wrap=True, justify="start"),
        mo.hstack([browse_search, browse_window, browse_n, browse_seed], wrap=True, justify="start"),
    ])
    return (
        browse_age,
        browse_cait,
        browse_collection,
        browse_corpus,
        browse_disagreement,
        browse_gra,
        browse_lemma,
        browse_majority,
        browse_match,
        browse_n,
        browse_polar,
        browse_qwen,
        browse_role,
        browse_search,
        browse_seed,
        browse_window,
    )


@app.cell
def _(
    browse,
    browse_age,
    browse_cait,
    browse_collection,
    browse_corpus,
    browse_disagreement,
    browse_gra,
    browse_lemma,
    browse_majority,
    browse_match,
    browse_n,
    browse_polar,
    browse_qwen,
    browse_role,
    browse_search,
    browse_seed,
    browse_window,
    ch,
    mo,
    pd,
    re,
    utterances,
):
    _keep = pd.Series(True, index=browse.index)
    for _column, _ui in [("lemma", browse_lemma), ("category_gra", browse_gra), ("category_cait", browse_cait), ("category_qwen", browse_qwen), ("category_majority", browse_majority),
                         ("speaker_role", browse_role), ("corpus_name", browse_corpus), ("collection_name", browse_collection)]:
        if _ui.value:
            _keep &= browse[_column].isin(_ui.value)
    if browse_disagreement.value == "any clausal disagreement":
        _keep &= ~browse.disagreement.isin(["parsers agree (clausal)", "one parser only"])
    elif browse_disagreement.value != "any":
        _keep &= browse.disagreement == browse_disagreement.value
    if browse_match.value != "any":
        _keep &= browse.match == browse_match.value
    if browse_polar.value != "any":
        _keep &= browse.polar_gra.eq(browse_polar.value == "polar")
    _low, _high = browse_age.value
    if (_low, _high) != (0, 12):
        _keep &= (browse.age_years >= _low) & ((browse.age_years <= _high) | (_high == 12))
    _error = None
    if browse_search.value:
        try:
            _keep &= browse.gloss.str.contains(browse_search.value, flags=re.IGNORECASE, regex=True, na=False)
        except re.error as e:
            _error = f"bad regex: {e}"
    _matches = browse[_keep]
    browse_shown = ch.with_context(
        _matches.sample(min(browse_n.value, len(_matches)), random_state=int(browse_seed.value)).reset_index(drop=True),
        utterances, window=browse_window.value,
    )
    _columns = ["lemma", "form", "category_gra", "detail_gra", "category_cait", "detail_cait", "category_qwen", "category_majority", "vote", "disagreement", "polar_gra",
                "speaker_code", "speaker_role", "corpus_name", "age_years", "context"]


    def _style(row_id, column, value):
        match = browse_shown.match.iloc[int(row_id)]
        if browse_shown.disagreement.iloc[int(row_id)].startswith("no majority"):
            return {"backgroundColor": "rgba(128, 0, 128, 0.14)", "fontWeight": "bold" if column.startswith("category") else "normal"}
        if match == "disagree":
            return {"backgroundColor": "rgba(227, 73, 72, 0.16)", "fontWeight": "bold" if column.startswith("category") else "normal"}
        if match != "agree":
            return {"backgroundColor": "rgba(237, 161, 0, 0.16)"}
        return {}


    browse_table = mo.ui.table(
        browse_shown[_columns], selection="single", style_cell=_style, wrapped_columns=["context"],
        page_size=20, show_column_summaries=False,
        label=f"{len(_matches):,} matching tokens ({(_matches.match == 'disagree').mean():.0%} %gra/CAIT disagreements, {_matches.disagreement.str.startswith('no majority').sum():,} with no 2-of-3 majority); showing {len(browse_shown)}",
    )
    mo.vstack([mo.md(f"**{_error}**") if _error else mo.md(""), browse_table])
    return browse_shown, browse_table


@app.cell
def _(
    browse_shown,
    browse_table,
    browse_window,
    compare_parses,
    mo,
    re,
    utterances,
):
    if browse_table.value is None or len(browse_table.value) == 0:
        _out = mo.md("*Select a row above to see its parses and context.*")
    else:
        _row = browse_shown.loc[browse_table.value.index[0]]
        _window = max(browse_window.value, 3)
        _turns = utterances[(utterances.transcript_id == _row.transcript_id)
                            & utterances.utterance_order.between(_row.utterance_order - _window, _row.utterance_order + _window)].sort_values("utterance_order")
        _lines = []
        for _t in _turns.itertuples():
            _text = f"{_t.speaker_code}: {_t.gloss}"
            if _t.id == _row.id:
                _text = "**" + re.sub(rf"(?<!\S){re.escape(_row.form)}(?!\S)", lambda m: f"<mark>{m.group(0)}</mark>", _text) + "**"
            _lines.append(f"- {_text}")
        _age = "unknown" if _row.age_years != _row.age_years else f"{_row.age_years} years"
        _out = mo.vstack([
            mo.md(
                f"**{_row.lemma}** · %gra `{_row.category_gra}/{_row.detail_gra}` · CAIT `{_row.category_cait}/{_row.detail_cait}` · Qwen `{_row.category_qwen}` · majority `{_row.category_majority}` ({_row.vote}) · {_row.disagreement}\n\n"
                f"{_row.corpus_name} ({_row.collection_name}) · {_row.speaker_code} ({_row.speaker_role}) · target child {_age} · "
                f"{_row.type} · utterance {_row.id}\n\n" + "\n".join(_lines)
            ),
            compare_parses(int(_row.id)),
        ])
    _out
    return


if __name__ == "__main__":
    app.run()
