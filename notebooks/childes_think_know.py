import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import re
    import sys

    import marimo as mo
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    import pandas as pd
    import spacy
    from better_profanity import profanity

    ROOT = mo.notebook_dir().parent
    sys.path.insert(0, str(ROOT))
    import utils
    from scripts import childes as ch

    return ROOT, ch, json, mo, np, pd, plt, profanity, re, spacy, utils


@app.cell
def _(mo):
    mo.md(r"""
    # think vs. know in CHILDES

    The syntactic-only hypothesis: a verb that occurs with both declarative and interrogative
    complements is veridical (responsive); one that occurs with only one is not. This notebook
    measures that input for *think* and *know* in Eng-NA + Eng-UK (childes-db 2026.1 on Redivis),
    and checks that every benchmark word is frequent enough for a CHILDES-trained model to learn.
    """)
    return


@app.cell
def _(ROOT, ch, spacy):
    CACHE = ROOT / "cache"
    THRESHOLD = 10
    utterances = ch.load_utterances(CACHE)
    token_tags = ch.load_token_tags(CACHE)
    vectors = spacy.load("en_core_web_lg", exclude=["tok2vec", "tagger", "parser", "attribute_ruler", "lemmatizer", "ner", "senter"])
    return CACHE, THRESHOLD, token_tags, utterances, vectors


@app.cell
def _(utterances):
    utterances.groupby("collection_name").agg(
        utterances=("id", "size"), words=("num_tokens", "sum"), transcripts=("transcript_id", "nunique")
    ).assign(target_child_share=utterances.groupby("collection_name").speaker_role.apply(lambda r: (r == "Target_Child").mean()))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Vocabulary frequency

    For a single word $w$, $\mathrm{count}(w)$ is its number of whitespace-token occurrences
    across all lowercased glosses (xxx/yyy/www dropped). A multiword entry $p$ gets its
    whole-word phrase count, and $\min_{w \in p} \mathrm{count}(w)$. An entry is **below threshold**
    when that minimum is under 10: some word in it is too rare to learn. Templates like
    `<person>'s` are skipped.
    """)
    return


@app.cell
def _(ROOT, ch, pd, utterances):
    counts = ch.word_counts(utterances.gloss)
    vocabulary = pd.read_csv(ROOT / "benchmark" / "data" / "vocabulary.csv")
    vocabulary = vocabulary[~vocabulary.word.str.contains("<")].assign(form=lambda v: v.word.str.lower())
    _multi = [f for f in vocabulary.form.unique() if " " in f]
    _phrases = ch.phrase_counts(utterances.gloss, _multi)
    vocab_freq = vocabulary[["word", "slot", "form"]].assign(
        count=lambda v: [_phrases[f] if f in _phrases else counts[f] for f in v.form],
        min_word_count=lambda v: [min(counts[w] for w in f.split()) for f in v.form],
        rarest_word=lambda v: [min(f.split(), key=counts.__getitem__) for f in v.form],
    ).assign(below_threshold=lambda v: v.min_word_count < 100).drop_duplicates(["form", "slot"])
    vocab_freq.sort_values("min_word_count")
    return counts, vocab_freq


@app.cell
def _(mo):
    mo.md(r"""
    `vocabulary.csv` keeps two frequency columns, for thresholding its entries later:

    - `childes_count`: $\mathrm{count}(w)$, or the whole-word phrase count for a multiword entry.
    - `childes_lemma_count`: $\mathrm{count}(\ell)$, the number of CHILDES morphemes (`token_morpheme`,
      stems and clitics alike) with lemma $\ell$, where a word's $\ell$ is the lemma CHILDES most often
      gives its stem morpheme (*papers* → *paper*, *hid* → *hide*, *message's* → *message*). A
      contraction unattested as a gloss (*meeting's*) takes its base word's lemma; any other
      unattested word counts 0. A multiword entry gets its rarest word's lemma count,
      $\min_{w \in p} \mathrm{count}(\mathrm{lemma}(w))$. Templates like `<person>'s` stay blank.
    """)
    return


@app.cell
def _(CACHE, ROOT, ch, pd, re, vocab_freq):
    _path = ROOT / "benchmark" / "data" / "vocabulary.csv"
    _vocab = pd.read_csv(_path, dtype=str, keep_default_na=False)
    _forms = _vocab.word.str.lower()
    _entry_counts = dict(zip(vocab_freq.form, vocab_freq["count"]))
    _gloss_lemmas = ch.load_gloss_lemmas(CACHE).sort_values("count", ascending=False).drop_duplicates("gloss")
    _lemma_of = dict(zip(_gloss_lemmas.gloss, _gloss_lemmas.lemma))
    _lemma_counts = ch.load_lemma_counts(CACHE).set_index("lemma")["count"]
    _vocab["childes_count"] = [str(_entry_counts[f]) if f in _entry_counts else "" for f in _forms]
    _vocab["childes_lemma_count"] = [
        str(min(int(_lemma_counts.get(_lemma_of.get(w, _lemma_of.get(re.sub(r"'(s|re|ll|ve|d|m)$|n't$", "", w))), 0)) for w in f.split())) if f in _entry_counts else "" for f in _forms
    ]
    _vocab.to_csv(_path, index=False)
    _vocab[["word", "slot", "childes_count", "childes_lemma_count"]]
    return


@app.cell
def _(mo):
    mo.md(r"""
    Every word in the benchmark itself (CHILDES-formatted `sentences_with_variants.csv`, so
    contractions stay single tokens as in CHILDES glosses), with the same threshold:
    """)
    return


@app.cell
def _(ROOT, THRESHOLD, ch, counts, pd, utils):
    _sentences = pd.read_csv(ROOT / "benchmark" / "data" / "sentences_with_variants.csv").sentence
    _formatted = [utils.normative_to_childes_formatting(s) for s in _sentences]
    benchmark_words = pd.Series(ch.word_counts(_formatted)).rename("benchmark_count").to_frame()
    benchmark_words = benchmark_words[~benchmark_words.index.str.match(r"^[.,?!;]$|^\*")]
    benchmark_words["childes_count"] = [counts[w] for w in benchmark_words.index]
    rare_benchmark_words = benchmark_words[benchmark_words.childes_count < THRESHOLD].sort_values("childes_count")
    rare_benchmark_words
    return (rare_benchmark_words,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Alternatives for rare words

    Each word's tag is its most frequent CHILDES %mor tag: part of speech plus word-level
    features (`noun-Plur`, `verb-Fin Past`), so a replacement keeps number, tense and gender.
    Case, subject agreement and mood vary with the utterance, so they are dropped. An unattested
    word takes the tag of its nearest attested neighbour. Candidates are words with that tag and
    $\mathrm{count} \ge 10$, ranked by cosine similarity of spaCy `en_core_web_lg` vectors (md shares 20k vectors across
    its whole vocabulary, so rare words get their neighbours' vectors):
    $\cos(v_w, v_c) = v_w \cdot v_c / (\lVert v_w \rVert \lVert v_c \rVert)$. Similarity ranks
    plausible swaps; the `requires` features in `vocabulary.csv` (breakable, liquid, ...) still
    need a manual check.
    """)
    return


@app.cell
def _(
    THRESHOLD,
    ch,
    counts,
    pd,
    profanity,
    rare_benchmark_words,
    token_tags,
    vectors,
    vocab_freq,
):
    tags = ch.word_tags(token_tags)
    # Profanity is grammatical but inappropriate in a child-directed benchmark
    profanity.load_censor_words()
    _rare_vocab = {w for f in vocab_freq.form for w in f.split() if counts[w] < THRESHOLD}
    _rare_all = _rare_vocab | set(rare_benchmark_words.index)
    no_vector = sorted(w for w in _rare_all if vectors.vocab[w].vector_norm == 0)
    _rare = sorted(_rare_all - set(no_vector))
    alternative_words = ch.alternatives(_rare, tags, {w: c for w, c in counts.items() if not profanity.contains_profanity(w)}, vectors, THRESHOLD)
    rare_alternatives = pd.DataFrame(
        [(w, counts[w], tag, ", ".join(f"{a} ({counts[a]:,})" for a in alts)) for w, (tag, alts) in alternative_words.items()],
        columns=["word", "childes_count", "tag", "alternatives"],
    ).sort_values("childes_count")
    rare_alternatives
    return (no_vector,)


@app.cell
def _(mo, no_vector):
    mo.md(f"""
    Rare words without a spaCy vector (no alternatives computed): {', '.join(no_vector) or 'none'}
    """)
    return


@app.cell
def _(ROOT, counts, pd):
    # rare_vocabulary.csv is hand-curated (started from alternative_words): one row per word, each
    # rare word ("original") followed by the alternatives kept for it; this only refreshes the counts
    _path = ROOT / "benchmark" / "data" / "rare_vocabulary.csv"
    rare_vocabulary = pd.read_csv(_path, keep_default_na=False).assign(childes_count=lambda v: [counts[w] for w in v.word])
    rare_vocabulary.to_csv(_path, index=False)
    rare_vocabulary
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Whole-sentence frequency

    How often each benchmark sentence (base and lexical variants) occurs verbatim as a CHILDES
    utterance: lowercased glosses (xxx/yyy/www dropped) against the CHILDES-formatted sentence
    without punctuation. A mini-discourse is matched turn by turn; `count` is its rarest turn's
    count and `turn_counts` lists each turn's.
    """)
    return


@app.cell
def _(ROOT, ch, pd, re, utils, utterances):
    _utterance_counts = pd.Series([" ".join(ch.tokens(g)) for g in utterances.gloss]).value_counts()
    _s = pd.read_csv(ROOT / "benchmark" / "data" / "sentences_with_variants.csv").drop_duplicates("sentence")
    _turns = [
        [" ".join(w for w in t.split() if w not in utils.PUNCTUATION) for t in re.split(r"\*\w+:", utils.normative_to_childes_formatting(x)) if t.strip()]
        for x in _s.sentence
    ]
    _turn_counts = [[int(_utterance_counts.get(t, 0)) for t in ts] for ts in _turns]
    sentence_freq = _s[["sentence", "paradigm", "variant_id", "grammaticality"]].assign(
        count=[min(c) for c in _turn_counts],
        turn_counts=[", ".join(map(str, c)) if len(c) > 1 else "" for c in _turn_counts],
    ).sort_values("count", ascending=False)
    sentence_freq
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Complement classification

    Each mental-verb token (a `ch.TARGET_FORMS` stem tagged verb on the CHILDES %mor tier) is
    classified from its CHILDES %gra dependency parse (UD relations). xxx/yyy/www carry no %gra
    and are dropped; utterances with any other unparsed token are skipped. UD attaches a PP's
    noun as `obl` with the preposition as its `case` dependent, and keeps *n't* on its auxiliary
    (*don't* is one token). %gra gives a clitic (the *'s* of *there's*) an index but no token
    row, so its dependents would be cut off; it is rebuilt and attached to the verb before it
    (see `ch._gra_nodes`). Only dependents whose whole span is right of the verb count as
    complements, checked in this order:

    - **interrogative**: a clausal dependent (ccomp/xcomp/advcl) *opened* by *whether*, *if*, or a
      wh-word (skipping fillers and the clause's own non-wh adverbs: *know [exactly where...]*);
      a wh-word object (*you know what?*, `wh_bare`; *I know what you mean*, `wh_object`, where
      free relatives and concealed questions are indistinguishable); a wh-determiner opening the
      object (*know [which one]*, `wh_noun_phrase`); a bare wh-adverb (*I don't know [why]*,
      `wh_bare`). A wh-word deeper in the clause (*think [you know what this is]*) or in an
      object's relative clause (*know [a lady who...]*) does not count.
    - **declarative**: a ccomp otherwise (`that` if it starts with complementizer *that*, else `zero`).
      A clause whose first *if*/wh-word sits in an adverbial or subject clause inside it is
      declarative too (`adjunct_first`: *I think [if you push it] it'll go*, *I think [what we'll do] is play*),
      as is an *if*-clause followed by the clause it conditions. An *if*-clause %gra labels advcl is a
      conditional adjunct and is skipped.
    - **infinitival** (*think to*), **so** (*think so*), **NP** (object), **PP** (*about*/*of*).
    - With nothing to the right: **matrix_wh** (*what do you think?*), **left_clause**
      (parentheticals, *it's raining I think*), else **none** (*I don't know*).

    `polar` marks a verb heading a yes/no question: an auxiliary before its subject and no
    matrix wh-word (*do you know where it is?*; not *you know what?*, which has no inversion).

    Labels: for think/know, a 2-of-3 vote of %gra, CAIT (a RoBERTa-large biaffine parser trained on
    UD_English-CHILDES, `scripts/cait_parse.py`) and Qwen on declarative / interrogative / other, with
    CAIT's label where there is no majority (`ch.majority_verbs`); other mental verbs keep %gra's
    labels. How the parsers compare with each other, with gold trees and with the hand annotations,
    the post hoc fixes, and why this pipeline was chosen are in `notebooks/childes_parsers.py`.
    """)
    return


@app.cell
def _(CACHE, ch, pd, utterances):
    # the post hoc pipeline (post_hoc=True, the default): retraced words dropped, discourse know
    # what/who, uninverted polar questions; it is compared with the original pipeline in notebooks/childes_parsers.py
    target_tokens = ch.load_target_tokens(CACHE)
    _speaker = lambda v: v.assign(speaker=v.speaker_role.eq("Target_Child").map({True: "target child", False: "other speakers"}))
    gra_verbs = _speaker(ch.classify_gra_utterances(target_tokens, utterances))
    gra_think_know = gra_verbs[gra_verbs.lemma.isin(["think", "know"])]
    cait_parses = pd.read_parquet(CACHE / "childes_mental_verb_cait.parquet")
    # other spellings %mor tags as the verb (fink, knowed, thinked) count for CAIT too, in their own utterances
    cait_verbs = ch.classify_cait(cait_parses, utterances, variants=ch.variant_targets(gra_verbs))
    qwen_labels = ch.load_qwen_labels(CACHE)
    # think/know labels used from here on: a 2-of-3 vote of %gra, CAIT and Qwen on the clausal decision,
    # CAIT's label with no majority (ch.majority_verbs; see "Labels for the ablation" in notebooks/childes_parsers.py). Other
    # mental verbs keep %gra's labels. gra_verbs / gra_think_know and cait_verbs are the parsers alone.
    think_know = ch.majority_verbs(gra_verbs, cait_verbs, qwen_labels)
    verbs = pd.concat([gra_verbs[~gra_verbs.lemma.isin(["think", "know"])], think_know], ignore_index=True)
    return think_know, verbs


@app.cell
def _(mo):
    mo.md(r"""
    ## Complement distribution

    Per lemma $v$ with category counts $n_c$ and total $N = \sum_c n_c$:

    - $\text{p\_decl\_of\_clausal} = n_\text{decl} / (n_\text{decl} + n_\text{interrog})$, and $\text{p\_interrog\_of\_clausal} = 1 - \text{p\_decl\_of\_clausal}$
    - $\text{p\_other} = 1 - (n_\text{decl} + n_\text{interrog}) / N$, and $\text{p\_none} = n_\text{none} / N$

    `total` counts the classified verb tokens. The raw form count (whole-word matches of the
    `ch.TARGET_FORMS` forms, e.g. think/thinks/thinking/thought) also includes nouns (*a thought*,
    *a dream*), shown for comparison.
    """)
    return


@app.cell
def _(ch, counts, pd, verbs):
    category_counts = ch.category_table(verbs)
    category_counts.assign(raw_form_count=pd.Series({l: sum(counts[f] for f in fs) for l, fs in ch.TARGET_FORMS.items()})).sort_values("total", ascending=False)
    return (category_counts,)


@app.cell
def _(mo):
    mo.md(r"""
    Polar questions: per lemma and complement type, the share of tokens whose verb heads a yes/no
    question (`polar`, from subject–auxiliary inversion: *do you know where it is?*, *do you think
    it's raining?*). Intonation-only questions (*you know what?*) are not counted.
    """)
    return


@app.cell
def _(ch, verbs):
    ch.polar_table(verbs).sort_values(("interrogative", "n"), ascending=False)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## All mental verbs

    Per verb: $p = n_\text{interrog} / (n_\text{decl} + n_\text{interrog})$ with its transcript-bootstrap
    95% CI (see below), and how often the verb occurs (classified verb tokens, all complement types).
    Color is the class the verb is usually described as belonging to (`ch.VERB_CLASSES`):
    responsive verbs should take both complement types, anti-rogative ones declaratives only,
    rogative ones interrogatives only.
    """)
    return


@app.cell
def _(ch, verbs):
    p_interrog = ch.bootstrap_p_interrog(verbs)
    return (p_interrog,)


@app.cell(hide_code=True)
def _(CACHE, category_counts, ch, p_interrog, plt, utils):
    _colors = {"responsive": "#2a78d6", "anti-rogative": "#eb6834", "rogative": "#1baf7a", "other": "#b8b6b0"}
    _rows = p_interrog.join(category_counts[["declarative", "interrogative", "total"]]).sort_values("p_interrog")
    _color = [_colors[ch.VERB_CLASSES[l]] for l in _rows.index]
    _y = range(len(_rows))
    _fig, (_left, _right) = plt.subplots(1, 2, figsize=(10, 0.28 * len(_rows) + 1.2), sharey=True, gridspec_kw={"width_ratios": [3, 2]})
    _left.hlines(_y, _rows.ci_low, _rows.ci_high, color=_color, lw=2)
    _left.scatter(_rows.p_interrog, _y, color=_color, s=36, zorder=3)
    _left.set(xlim=(0, 1), xlabel="interrogative share of clausal complements", yticks=list(_y), yticklabels=_rows.index)
    _right.barh(_y, _rows.total, color=_color, height=0.7)
    _right.set(xscale="log", xlabel="verb tokens (log scale)")
    for _ax in (_left, _right):
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.tick_params(axis="y", length=0, labelsize=9)
        _ax.grid(axis="x", color="#e8e7e3", lw=0.8)
        _ax.set_axisbelow(True)
    for _label in _left.get_yticklabels():
        _label.set_fontweight("bold" if _label.get_text() in ("think", "know") else "normal")
    _left.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=2, label=k) for k, c in _colors.items()], frameon=False, fontsize=8, loc="lower right")
    _fig.tight_layout()
    utils.save_figure(_fig, str(CACHE / "figures" / "childes_mental_verbs.png"))
    _fig
    return


@app.cell
def _(think_know):
    think_know.groupby(["lemma", "category", "detail"]).size().rename("n").reset_index().query("category in ['declarative', 'interrogative']").pivot_table(index=["category", "detail"], columns="lemma", values="n", fill_value=0)
    return


@app.cell
def _(mo):
    mo.md(r"""
    By speaker (models train on all speakers; child-directed input is `other speakers`), by
    CHILDES speaker role (most frequent first), and by target-child age in years (ages are stored in days):
    """)
    return


@app.cell
def _(ch, think_know):
    ch.category_table(think_know, by=["speaker"]).reorder_levels(["speaker", "lemma"]).sort_index()
    return


@app.cell
def _(ch, pd, think_know):
    _roles = think_know.speaker_role.value_counts().index
    _table = ch.category_table(think_know, by=["speaker_role"]).reorder_levels(["speaker_role", "lemma"])
    # every role gets a know and a think row, zero counts included
    _counts = [c for c in _table.columns if not c.startswith("p_")]
    _table.reindex(pd.MultiIndex.from_product([_roles, ["know", "think"]], names=_table.index.names)).fillna({c: 0 for c in _counts}).astype({c: int for c in _counts})
    return


@app.cell
def _(ch, pd, think_know, utterances):
    _bins, _labels = [0, 2, 3, 4, 5, 6, float("inf")], ["<2", "2", "3", "4", "5", "6+"]
    _utterance_age = pd.cut(utterances.target_child_age / 365.25, _bins, labels=_labels, right=False).rename("age_years")
    _utterance_speaker = utterances.speaker_role.eq("Target_Child").map({True: "target child", False: "other speakers"}).rename("speaker")
    # words spoken in transcripts of a target child that age, by all speakers and by each speaker group
    _words = pd.concat([
        utterances.num_tokens.groupby([_utterance_age, pd.Series("all speakers", utterances.index, name="speaker")], observed=True).sum(),
        utterances.num_tokens.groupby([_utterance_age, _utterance_speaker], observed=True).sum(),
    ]).rename("words_spoken")
    _aged = think_know.assign(age_years=pd.cut(think_know.target_child_age / 365.25, _bins, labels=_labels, right=False)).dropna(subset=["age_years"])
    age_table = pd.concat([
        ch.category_table(_aged.assign(speaker="all speakers"), by=["age_years", "speaker"]),
        ch.category_table(_aged, by=["age_years", "speaker"]),
    ]).join(_words, on=["age_years", "speaker"]).sort_index()
    age_table = age_table.assign(pct_of_words=100 * age_table.total / age_table.words_spoken)
    age_table[["declarative", "interrogative", "total", "words_spoken", "pct_of_words", "p_decl_of_clausal", "p_interrog_of_clausal"]]
    return (age_table,)


@app.cell(hide_code=True)
def _(CACHE, age_table, plt, utils):
    _colors = {"know": "#2a78d6", "think": "#eb6834"}
    _groups = ["target child", "other speakers", "all speakers"]
    _fig, _axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for _ax, _speaker in zip(_axes, _groups):
        for _lemma, _color in _colors.items():
            _rows = age_table.xs((_lemma, _speaker), level=["lemma", "speaker"])
            _ax.plot(_rows.index.astype(str), _rows.pct_of_words, color=_color, lw=2, marker="o", ms=4, label=_lemma)
        _ax.set(title=_speaker, xlabel="target-child age (years)")
        _ax.title.set_size(10)
        _ax.spines[["top", "right"]].set_visible(False)
    _axes[0].set_ylabel("% of words spoken")
    _axes[0].legend(frameon=False, fontsize=8)
    _axes[0].set_ylim(bottom=0)
    _fig.tight_layout()
    utils.save_figure(_fig, str(CACHE / "figures" / "childes_frequency_by_age.png"))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Verb frequency

    The 50 most frequent verbs across all speakers, counting each %mor `verb` token toward its stem
    (*knows*, *knew* → *know*). Auxiliaries and copulas carry their own tags, so they're excluded.
    """)
    return


@app.cell(hide_code=True)
def _(CACHE, ch, plt, utils):
    verb_stems = ch.load_verb_stems(CACHE).nlargest(50, "count").iloc[::-1]
    _colors = {"know": "#2a78d6", "think": "#eb6834"}
    _fig, _ax = plt.subplots(figsize=(6, 10))
    _ax.barh(verb_stems.stem, verb_stems["count"], color=[_colors.get(s, "#b8b6b0") for s in verb_stems.stem], height=0.75)
    _ax.set(xlabel="verb tokens", ylim=(-0.6, len(verb_stems) - 0.4))
    _ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1000:.0f}k")
    _ax.tick_params(axis="y", length=0, labelsize=8)
    _ax.spines[["top", "right", "left"]].set_visible(False)
    _fig.tight_layout()
    utils.save_figure(_fig, str(CACHE / "figures" / "childes_top_verbs.png"))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Is the contrast categorical?

    The hypothesis reads "occurs with both" categorically, so a handful of genuine *think* +
    interrogative tokens would count. Utterances within a transcript are correlated, so the 95% CI
    on $p = n_\text{interrog} / (n_\text{decl} + n_\text{interrog})$ comes from resampling
    transcripts with replacement (2000 draws). Below that: how many corpora have any *think* +
    interrogative token, and a sample of such tokens with the turn before and after (speaker codes
    as in the transcript, the token's own turn in brackets), for checking by hand whether they are
    parse errors.
    """)
    return


@app.cell
def _(p_interrog):
    p_interrog.loc[["know", "think"]]
    return


@app.cell
def _(think_know):
    _clausal = think_know[think_know.category.isin(["declarative", "interrogative"])]
    _by_corpus = _clausal.groupby(["lemma", "corpus_name"]).category.agg(interrog=lambda c: (c == "interrogative").sum(), clausal="size")
    _by_corpus.groupby("lemma").agg(
        corpora=("clausal", "size"),
        corpora_with_interrog=("interrog", lambda n: (n > 0).sum()),
        median_interrog_share=("interrog", lambda n: (n / _by_corpus.loc[n.index, "clausal"]).median()),
    )
    return


@app.cell
def _(ch, utterances, verbs):
    think_interrogatives = ch.with_context(verbs.query("lemma == 'think' and category == 'interrogative'"), utterances)[["detail", "speaker", "speaker_code", "corpus_name", "text", "context"]]
    think_interrogatives.sample(min(60, len(think_interrogatives)), random_state=0).sort_values("detail")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Ablation sweep

    Let $I_k$, $D_k$, $N_k$ be know's interrogative, declarative and total counts, and $I_t$, $D_t$
    think's. Removing a fraction $f$ of know + interrogative uses leaves know with ratio
    $D_k / ((1-f) I_k)$ and removes a share $f I_k / N_k$ of all know uses (the confound).
    Counterfactual 1 relabels those $f I_k$ uses as think, giving think the ratio $D_t / (I_t + f I_k)$.

    **Figure criterion.** If the input supports the syntactic hypothesis, know's ratio at $f = 0$
    sits well below think's (know takes far more interrogatives), and the two curves cross for
    some $f$. The right panel tests the planning claim that full ablation removes over half of know's uses:
    it holds if the curve ends above 0.5 at $f = 1$.

    **Augmentation (counterfactual 2, bottom row).** Add $m I_k$ think + interrogative uses and leave
    know as observed. Think's ratio becomes $D_t / (I_t + m I_k)$, and the added uses are a share
    $m I_k / (N_t + m I_k)$ of all think uses (the confound: synthetic think input). Think's ratio falls
    to know's observed $D_k / I_k$ at $m^* = (D_t I_k / D_k - I_t) / I_k$. The criterion: the think curve
    crosses know's line at $m^*$. The right panel shows how much of think's input that takes.
    """)
    return


@app.cell
def _(category_counts, ch, np):
    sweep = ch.ablation_sweep(category_counts, np.linspace(0, 1, 11))
    augmentation = ch.augmentation_sweep(category_counts, np.linspace(0, 8, 33))
    augmentation_crossing = ch.augmentation_crossing(category_counts)
    sweep
    return augmentation, augmentation_crossing, sweep


@app.cell
def _(augmentation_crossing, category_counts, mo):
    _added = augmentation_crossing * category_counts.loc["know", "interrogative"]
    mo.md(f"""
    Augmentation crossing: $m^* = {augmentation_crossing:.2f}$, i.e. {_added:,.0f} added think + interrogative
    uses, {_added / (category_counts.loc["think", "total"] + _added):.0%} of all think uses.
    """)
    return


@app.cell
def _(
    CACHE,
    augmentation,
    augmentation_crossing,
    category_counts,
    plt,
    sweep,
    utils,
):
    _blue, _orange, _muted = "#2a78d6", "#eb6834", "#52514e"
    _know, _think = category_counts.loc["know"], category_counts.loc["think"]
    _fig, ((_left, _right), (_aug_left, _aug_right)) = plt.subplots(2, 2, figsize=(10, 7.4))
    _left.plot(sweep.fraction, sweep.know_decl_per_interrog, color=_blue, lw=2, marker="o", ms=4, label="know, interrogatives removed")
    _left.plot(sweep.fraction, sweep.think_decl_per_interrog_cf1, color=_orange, lw=2, marker="o", ms=4, label="think, removed uses relabeled as think")
    _left.axhline(_think.declarative / _think.interrogative, color=_orange, lw=1, ls="--", label="think, observed")
    _left.set(yscale="log", xlabel="fraction f of know + interrogative uses moved", ylabel="declarative per interrogative", title="ablation")
    _left.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.9))
    _right.plot(sweep.fraction, sweep.share_of_know_removed, color=_blue, lw=2, marker="o", ms=4)
    _right.axhline(0.5, color=_muted, lw=1, ls=":")
    _right.set(xlabel="fraction f of know + interrogative uses removed", ylabel="share of all know uses removed", ylim=(0, 1))
    _aug_left.plot(augmentation.multiple, augmentation.think_decl_per_interrog, color=_orange, lw=2, marker="o", ms=3, label="think, interrogatives added")
    _aug_left.axhline(_think.declarative / _think.interrogative, color=_orange, lw=1, ls="--", label="think, observed")
    _aug_left.axhline(_know.declarative / _know.interrogative, color=_blue, lw=1, ls="--", label="know, observed")
    _aug_left.axvline(augmentation_crossing, color=_muted, lw=1, ls=":")
    _aug_left.annotate(f"m* = {augmentation_crossing:.1f}", (augmentation_crossing, 30), xytext=(4, 0), textcoords="offset points", color=_muted, fontsize=8)
    _aug_left.set(yscale="log", xlabel="think + interrogative uses added (multiples m of know's)", ylabel="declarative per interrogative", title="augmentation")
    _aug_left.legend(frameon=False, fontsize=8, loc="center right")
    _aug_right.plot(augmentation.multiple, augmentation.share_of_think_added, color=_orange, lw=2, marker="o", ms=3)
    _aug_right.axvline(augmentation_crossing, color=_muted, lw=1, ls=":")
    _aug_right.axhline(0.5, color=_muted, lw=1, ls=":")
    _aug_right.set(xlabel="think + interrogative uses added (multiples m of know's)", ylabel="share of all think uses added", ylim=(0, 1))
    for _ax in (_left, _right, _aug_left, _aug_right):
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.title.set_size(10)
    _fig.tight_layout()
    utils.save_figure(_fig, str(CACHE / "figures" / "childes_ablation_sweep.png"))
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Matched removal.** Remove the same number $n$ of think + declarative and know + interrogative uses,
    and track each verb's interrogative share of its clausal complements, $I / (D + I)$. $n$ runs up to
    know's $I_k$, the smaller of the two counts.
    """)
    return


@app.cell
def _(category_counts, np, pd):
    _know, _think = category_counts.loc["know"], category_counts.loc["think"]
    _n = np.linspace(0, min(_know.interrogative, _think.declarative), 41)
    matched_removal = pd.DataFrame({
        "n_removed": _n,
        "fraction_of_know_interrog": _n / _know.interrogative,
        "fraction_of_think_decl": _n / _think.declarative,
        "know_p_interrog": (_know.interrogative - _n) / (_know.declarative + _know.interrogative - _n),
        "think_p_interrog": _think.interrogative / (_think.declarative - _n + _think.interrogative),
    })
    matched_removal
    return (matched_removal,)


@app.cell
def _(CACHE, category_counts, matched_removal, plt, utils):
    _blue, _orange = "#2a78d6", "#eb6834"
    _fig, (_by_n, _by_frac) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for _ax, _x, _xlabel in [
        (_by_n, matched_removal.n_removed, "uses removed from each (n)"),
        (_by_frac, matched_removal.fraction_of_know_interrog, "fraction of know + interrogative uses removed"),
    ]:
        _ax.plot(_x, matched_removal.know_p_interrog, color=_blue, lw=2, label="know (interrogatives removed)")
        _ax.plot(_x, matched_removal.think_p_interrog, color=_orange, lw=2, label="think (declaratives removed)")
        _ax.set(xlabel=_xlabel, ylim=(0, 1))
        _ax.spines[["top", "right"]].set_visible(False)
    _by_n.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    _by_n.set_ylabel("interrogative share of clausal complements")
    _by_n.legend(frameon=False, fontsize=8)
    _top = _by_frac.secondary_xaxis("top", functions=(
        lambda f: f * category_counts.loc["know", "interrogative"] / category_counts.loc["think", "declarative"],
        lambda g: g * category_counts.loc["think", "declarative"] / category_counts.loc["know", "interrogative"],
    ))
    _top.set_xlabel("fraction of think + declarative uses removed", fontsize=9)
    _fig.suptitle("matched removal of think + declarative and know + interrogative", fontsize=10)
    _fig.tight_layout()
    utils.save_figure(_fig, str(CACHE / "figures" / "childes_matched_removal.png"))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Ablation planning

    How many uses each planned manipulation changes, on the CHILDES think/know counts above (all
    speakers, post hoc pipeline). $D$, $I$, $N$ are a verb's declarative, interrogative and total
    counts; the interrogative share is $I / (D + I)$.

    1. **Remove** $n_1 = I_k - D_k$ know + interrogative uses (know's share falls to 50%) and the same
       number of think + declarative uses, so the two verbs stay equally frequent.
       *Control:* remove $n_1$ random know uses and $n_1$ random think uses.
    2. **Relabel** $n_2$ think + declarative uses as interrogative, until think's share equals know's:
       $n_2 = p_k (D_t + I_t) - I_t$.
    3. **Relabel** $n_3$ know + interrogative uses as declarative, until know's share equals think's:
       $n_3 = I_k - p_t (D_k + I_k)$.

    **2 and 3 in parallel** (bottom left): relabel $n_t$ think declaratives and $n_k$ know
    interrogatives so both verbs meet at a common share $p$: $n_t = p\,(D_t + I_t) - I_t$,
    $n_k = I_k - p\,(D_k + I_k)$ (`ch.parallel_relabelling`). Every $p$ between the two observed
    shares is an option; the ends are options 3 and 2. Two are marked: both at 50%, and the same
    number for each verb (`ch.parallel_relabelling_even`, about 29%).

    **Datasets.** `scripts/ablate_augment_dataset.py` writes each of these as an edited copy of the
    utterances (`cache/ablations/`), from the majority labels by default (`--parser gra` or `--parser cait` for one parser alone):
    `--mode remove` (option 1), `--mode relabel50`, `--mode relabel_even`, and `--mode
    relabel_grammatical`, the lowest common share reachable with grammatical know edits only
    (every such know interrogative, about 59%; green, bottom left). A declarative becomes
    interrogative by replacing *that* with *whether* or inserting *whether* before the clause; an
    interrogative becomes declarative by replacing its wh-word or *if/whether* with *that*.
    Grammatical swaps (*I don't know if he's here* → *that he's here*, adverbial *where/when/why/how*)
    are used first, then the rest, which lose an argument (*I know what you did* → *I know that you
    did*); `--any-opener` picks interrogatives at random instead. *Controls*: `--control` removes
    random know and think uses (option 1), or relabels the same numbers of declaratives and
    interrogatives chosen at random from both verbs (options 2 + 3).

    Relabelling can match the interrogative *share of clausal complements*, but not each category's
    share of *all* uses: think takes a clausal complement in a larger share of its uses than know
    does, and relabelling leaves that share unchanged (bottom right).
    """)
    return


@app.cell
def _(category_counts, ch):
    ablation_plan = ch.ablation_options(category_counts)
    ablation_plan.style.format({
        **{c: "{:,.0f}" for c in ["uses_changed", "know_total", "think_total"]},
        **{c: "{:.1%}" for c in ablation_plan.columns if c not in ("uses_changed", "know_total", "think_total")},
    }, na_rep="")
    return (ablation_plan,)


@app.cell
def _(mo):
    mo.md(r"""
    **Why removal alone can't make the two verbs alike.** For both verbs to reach a common
    interrogative share $p$, know must lose $I_k - D_k\,p/(1-p)$ interrogatives and think
    $D_t - I_t\,(1-p)/p$ declaratives. $p$ must lie between think's share and know's, and the total
    removed is smallest at either end, i.e. by ablating one verb alone (*Removing from both verbs at
    once*, right). Either end means
    deleting almost all of one category: nearly every know + interrogative use, or nearly every
    think + declarative use. Option 1 stops at know at 50%, where think's share has barely moved.
    """)
    return


@app.cell
def _(
    CACHE,
    ablation_plan,
    ablation_summaries,
    category_counts,
    ch,
    json,
    matched_removal,
    np,
    plt,
    utils,
):
    _blue, _orange, _muted = "#2a78d6", "#eb6834", "#52514e"
    _know, _think = category_counts.loc["know"], category_counts.loc["think"]
    _share = lambda v: v.interrogative / (v.declarative + v.interrogative)
    _p_k, _p_t = _share(_know), _share(_think)
    _plan = ablation_plan
    _n1, _n2, _n3 = _plan.uses_changed.iloc[1:4]
    _comma = lambda v, _: f"{v:,.0f}"
    _fig, ((_opt1, _relabel), (_parallel, _shares)) = plt.subplots(2, 2, figsize=(11, 8))

    # option 1: matched removal (the sweep above), up to and past n1
    _opt1.plot(matched_removal.n_removed, matched_removal.know_p_interrog, color=_blue, lw=2, label="know, interrogatives removed")
    _opt1.plot(matched_removal.n_removed, matched_removal.think_p_interrog, color=_orange, lw=2, label="think, declaratives removed")
    _opt1.axvline(_n1, color=_muted, lw=1, ls=":")
    for _v, _c in ((_plan.know_p_interrog.iloc[1], _blue), (_plan.think_p_interrog.iloc[1], _orange)):
        _opt1.plot(_n1, _v, "o", color=_c, ms=5)
        _opt1.annotate(f"{_v:.1%}", (_n1, _v), xytext=(-8, 6), textcoords="offset points", ha="right", color=_c, fontsize=8)
    _opt1.annotate(f"option 1: n = {_n1:,.0f}\n({_plan.share_of_verb_uses.iloc[1]:.0%} of know's uses)", (_n1, 0.85), xytext=(6, 0), textcoords="offset points", color=_muted, fontsize=8)
    _opt1.set(xlabel="uses removed from each verb", ylabel="interrogative share of clausal complements", ylim=(0, 1), title="option 1: remove know interrog. + think decl.")
    _opt1.xaxis.set_major_formatter(_comma)
    _opt1.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.75))

    # options 2 and 3: relabel until the shares meet
    _x2 = np.linspace(0, _think.declarative, 200)
    _x3 = np.linspace(0, _know.interrogative, 200)
    _relabel.plot(_x2, (_think.interrogative + _x2) / (_think.declarative + _think.interrogative), color=_orange, lw=2, label="option 2: think decl. -> interrog.")
    _relabel.plot(_x3, (_know.interrogative - _x3) / (_know.declarative + _know.interrogative), color=_blue, lw=2, label="option 3: know interrog. -> decl.")
    _relabel.axhline(_p_k, color=_blue, lw=1, ls="--")
    _relabel.axhline(_p_t, color=_orange, lw=1, ls="--")
    for _n, _v, _c, _name, _row in ((_n2, _p_k, _orange, "2", 2), (_n3, _p_t, _blue, "3", 3)):
        _relabel.plot(_n, _v, "o", color=_c, ms=5)
        _relabel.annotate(f"{_name}: {_n:,.0f} ({_plan.share_of_category.iloc[_row]:.0%} of the category,\n{_plan.share_of_verb_uses.iloc[_row]:.0%} of the verb's uses)",
                          (_n, _v), xytext=(-150, 10) if _name == "2" else (8, 14), textcoords="offset points", color=_c, fontsize=8)
    _relabel.set(xlabel="uses relabelled", ylabel="interrogative share of clausal complements", ylim=(0, 1), title="options 2 and 3: relabel until the shares match")
    _relabel.xaxis.set_major_formatter(_comma)
    _relabel.legend(frameon=False, fontsize=8, loc="center right")

    # options 2 and 3 together: relabel both verbs until they meet at a common share p
    _r = ch.parallel_relabelling(category_counts, np.linspace(_p_t, _p_k, 300))
    _even = ch.parallel_relabelling_even(category_counts)
    _parallel.plot(_r.target_p_interrog, _r.think_decl_relabelled, color=_orange, lw=2, label="think: decl. -> interrog.")
    _parallel.plot(_r.target_p_interrog, _r.know_interrog_relabelled, color=_blue, lw=2, label="know: interrog. -> decl.")
    _parallel.plot(_r.target_p_interrog, _r.total_relabelled, color=_muted, lw=1.5, ls="--", label="total relabelled")
    _half, _eq = ch.parallel_relabelling(category_counts, [0.5, _even]).iloc
    _parallel.axvline(0.5, color=_muted, lw=1.2)
    for _y, _c in ((_half.think_decl_relabelled, _orange), (_half.know_interrog_relabelled, _blue), (_half.total_relabelled, _muted)):
        _parallel.plot(0.5, _y, "o", color=_c, ms=5)
    _parallel.annotate(f"both 50%: think {_half.think_decl_relabelled:,.0f},\nknow {_half.know_interrog_relabelled:,.0f}",
                       (0.5, _half.think_decl_relabelled), xytext=(6, -24), textcoords="offset points", fontsize=8)
    _parallel.axvline(_even, color=_muted, lw=1, ls=":")
    # the lowest common share reachable with grammatical know edits only (scripts/ablate_augment_dataset.py --mode relabel_grammatical)
    _gram = json.loads((CACHE / "ablations" / "relabel_grammatical_majority_seed0" / "summary.json").read_text())
    _p_gram = _gram["target_p_interrog"]
    _parallel.axvspan(0, _p_gram, color=_muted, alpha=0.07, lw=0)
    _parallel.annotate("shaded: some know edits ungrammatical", (_p_gram, 0), xytext=(0.58, 0.015), textcoords="axes fraction",
                       ha="center", va="bottom", color=_muted, fontsize=7)
    _parallel.axvline(_p_gram, color="#1baf7a", lw=1.4, ls="--")
    _parallel.plot(_p_gram, _gram["think_decl_to_interrog"], "o", color="#1baf7a", ms=5)
    _parallel.annotate(f"grammatical only: both {_p_gram:.1%}\nthink {_gram['think_decl_to_interrog']:,}, know {_gram['know_interrog_to_decl']:,}",
                       (_p_gram, _gram["know_interrog_to_decl"]), xytext=(0.985, 0.4), textcoords="axes fraction", ha="right", color="#1baf7a", fontsize=8,
                       arrowprops={"arrowstyle": "->", "color": "#1baf7a", "lw": 0.8})
    _parallel.plot(_even, _eq.think_decl_relabelled, "o", color=_muted, ms=5)
    _parallel.annotate(f"same number: {_eq.think_decl_relabelled:,.0f} each\n(both {_even:.1%})", (_even, _eq.think_decl_relabelled),
                       xytext=(6, -26), textcoords="offset points", fontsize=8)
    _parallel.set(xlim=(0, _p_k * 1.04), ylim=(0, max(_r.total_relabelled) * 1.12), xlabel="common interrogative share p (think and know)",
                  ylabel="uses relabelled", title="options 2 + 3 in parallel: relabel both until they meet")
    _parallel.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    _parallel.yaxis.set_major_formatter(_comma)
    _parallel.legend(frameon=False, fontsize=8, loc="upper left")

    # share of all uses by category: observed, option 1, and the combined options 2 + 3 we build datasets for
    _states = {"observed": "original", "option 1: remove": "remove", "2 + 3: grammatical only": "relabel_grammatical",
               "2 + 3: both at 50%": "relabel50", "2 + 3: same number": "relabel_even"}
    _y = np.arange(len(_states))
    for _off, _verb, _c in ((-0.2, "know", _blue), (0.2, "think", _orange)):
        _after = [ablation_summaries[_v]["after"][_verb] for _v in _states.values()]
        _d = np.array([_a["declarative"] / _a["total"] for _a in _after])
        _i = np.array([_a["interrogative"] / _a["total"] for _a in _after])
        _shares.barh(_y + _off, _d, 0.38, color=_c, alpha=0.45, label=f"{_verb}: declarative")
        _shares.barh(_y + _off, _i, 0.38, left=_d, color=_c, label=f"{_verb}: interrogative")
        for _yy, _a in zip(_y + _off, _after):
            _shares.annotate(f"{_a['p_interrog_of_clausal']:.0%} interrog.", (min(1, (_a["declarative"] + _a["interrogative"]) / _a["total"]), _yy),
                             xytext=(3, 0), textcoords="offset points", va="center", fontsize=7, color=_c)
    _shares.set(yticks=_y, yticklabels=list(_states), xlim=(0, 1), xlabel="share of the verb's uses (rest: NP, ellipsis, ...)",
                title="clausal complements as a share of all uses (datasets)")
    _shares.invert_yaxis()
    _shares.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)
    for _ax in (_opt1, _relabel, _parallel, _shares):
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.title.set_size(10)
    _fig.tight_layout()
    utils.save_figure(_fig, str(CACHE / "figures" / "childes_ablation_planning.png"))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Grammaticality of the relabelled datasets

    The relabel modes of `scripts/ablate_augment_dataset.py` edit the transcript text. A think
    declarative becomes interrogative by inserting *whether* (or replacing *that* with it): *you think
    he's a cowboy* → *you think whether he's a cowboy*, well formed though odd for an anti-rogative
    verb. A know interrogative becomes declarative by replacing its wh-word or *if/whether* with
    *that*. That keeps the sentence grammatical only when the replaced word is a complementizer
    (*if/whether*) or an adverbial *where/when/why/how* (with *how* not followed by a degree word):
    *I don't know if he's here* → *I don't know that he's here*. There are only about 5,300 such
    utterances, so the rest of each target is filled with edits that break the sentence:

    | kind | before | after | what breaks |
    |---|---|---|---|
    | argument wh-word (`wh_object`, `wh_clause`) | *do you know what that is* | *do you know that that is* | the clause loses an argument |
    | | *he still doesn't know what's going on* | *he still doesn't know that's going on* | the clause loses its subject |
    | *where* as the predicate | *I don't know where your piggy is* | *I don't know that your piggy is* | the copula has no predicate |
    | degree *how* | *do you know how old you are* | *do you know that old you are* | a degree phrase |
    | wh + noun (`wh_noun_phrase`) | *I don't know what kind of a bird* | *I don't know that kind of a bird* | a noun phrase, not a clause |
    | *how to* (`wh_object`, `wh_infinitive`) | *I know how to make my name* | *I know that to make my name* | |
    | bare wh-word (`wh_bare`) | *I don't know why* | *I don't know that* | grammatical, but *that* is a pronoun object |

    Grammatical edits are used first; the `_anyopener` versions pick know interrogatives at random
    instead. The tables below are read from each dataset's `changed.csv`.
    """)
    return


@app.cell
def _(CACHE, mo, pd):
    _dirs = sorted((CACHE / "ablations").glob("relabel*_majority_seed0"))
    relabel_edits = pd.concat([pd.read_csv(_d / "changed.csv").assign(version=_d.name.removesuffix("_majority_seed0")) for _d in _dirs], ignore_index=True)
    _to_decl = relabel_edits[relabel_edits.new_category == "declarative"]
    _by_version = _to_decl.groupby("version").agg(interrog_to_decl=("id", "size"), grammatical=("grammatical", "sum"))
    _by_version["ungrammatical"] = _by_version.interrog_to_decl - _by_version.grammatical
    _by_version["share_ungrammatical"] = _by_version.ungrammatical / _by_version.interrog_to_decl
    _by_version["decl_to_interrog"] = relabel_edits[relabel_edits.new_category == "interrogative"].groupby("version").size()
    _ungrammatical = _to_decl[~_to_decl.grammatical]
    _by_kind = pd.crosstab(_ungrammatical.version, _ungrammatical.detail)
    _even = relabel_edits[relabel_edits.version == "relabel_even"]
    _examples = pd.concat([
        _even[(_even.new_category == "declarative") & ~_even.grammatical].groupby("detail", group_keys=False).apply(lambda g: g.sample(min(len(g), 3), random_state=0)),
        _even[(_even.new_category == "declarative") & _even.grammatical].sample(4, random_state=0),
        _even[_even.new_category == "interrogative"].sample(4, random_state=0),
    ])[["lemma", "detail", "new_category", "grammatical", "old_gloss", "new_gloss"]]
    mo.vstack([
        mo.md("**Interrogative → declarative edits per dataset** (the declarative → interrogative edits are all grammatical)"),
        _by_version.style.format({"share_ungrammatical": "{:.0%}", "interrog_to_decl": "{:,}", "grammatical": "{:,}", "ungrammatical": "{:,}", "decl_to_interrog": "{:,}"}),
        mo.md("**Ungrammatical edits by the interrogative's detail**"),
        _by_kind,
        mo.md("**Examples from `relabel_even`** (ungrammatical by kind, then grammatical, then think declarative → interrogative)"),
        mo.ui.table(_examples, page_size=25, selection=None, show_column_summaries=False, wrapped_columns=["old_gloss", "new_gloss"]),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### All dataset versions

    Every edited copy of the corpus in `cache/ablations/`, read from its `summary.json`
    (`scripts/ablate_augment_dataset.py`, majority labels: `*_majority_seed0`): what it removes or relabels, how many of the
    know edits are ungrammatical, and each verb's interrogative share of clausal complements after.
    `original` is the unchanged corpus written the same way. Every `utterances.parquet` is ordered by
    transcript and position in it.
    The experimental versions are marked on the figures above: option 1 (`remove`, top left), and
    `relabel50`, `relabel_even` and `relabel_grammatical` (bottom left: both at 50%, the same number for
    each, and grammatical only). The `_anyopener` versions reach the same shares with more
    ungrammatical edits; the `_control` versions make the same numbers of changes at random.
    """)
    return


@app.cell
def _(CACHE, json, mo, np, pd):
    ablation_summaries = {_p.parent.name.removesuffix("_majority_seed0"): json.loads(_p.read_text())
                          for _p in sorted((CACHE / "ablations").glob("*_majority_seed0/summary.json"))}


    def _describe(s):
        if s["mode"] == "original":
            return "none (the corpus as is)", 0, 0, 0
        if s["mode"] == "remove":
            _what = "random know + think utterances" if s["control"] else "know interrog. + think decl. utterances"
            return f"remove {_what}", s["removed_per_verb"], s["removed_per_verb"], 0
        _what = "random decl. + interrog. (both verbs)" if s["control"] else "think decl. -> interrog., know interrog. -> decl."
        return f"relabel {_what}", s["think_decl_to_interrog"], s["know_interrog_to_decl"], s["ungrammatical_edits"]


    _rows = []
    for _name, _s in ablation_summaries.items():
        _change, _think, _know, _ungrammatical = _describe(_s)
        _before = _s["before"]
        _rows.append({
            "dataset": _name, "change": _change, "control": _s["control"],
            "utterances changed": _think + _know, "% of utterances": (_think + _know) / _s["utterances_before"],
            "think uses changed": _think, "% of think uses": _think / _before["think"]["total"],
            "know uses changed": _know, "% of know uses": _know / _before["know"]["total"],
            "ungrammatical edits": _ungrammatical, "% of edits ungrammatical": _ungrammatical / (_think + _know) if _think + _know else 0.0,
            "target share": _s.get("target_p_interrog", np.nan),
            "know interrog. share": _s["after"]["know"]["p_interrog_of_clausal"], "think interrog. share": _s["after"]["think"]["p_interrog_of_clausal"],
            "utterances": _s["utterances_after"],
        })
    ablation_datasets = pd.DataFrame(_rows)
    _pct = lambda v: "" if pd.isna(v) else f"{v:.2%}"
    _count = lambda v: f"{v:,}"
    mo.ui.table(
        ablation_datasets, selection=None, show_column_summaries=False, page_size=20, wrapped_columns=["change"],
        format_mapping={**{c: _pct for c in ablation_datasets.columns if "%" in c or "share" in c},
                        **{c: _count for c in ("utterances changed", "think uses changed", "know uses changed", "ungrammatical edits", "utterances")}},
    )
    return (ablation_summaries,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Removing from both verbs at once

    Any removal plan takes $x$ know + interrogative and $y$ think + declarative uses. The two verbs'
    interrogative shares are equal along one curve in the $(x, y)$ plane (left, black; each point
    on it is a common share $p$, from `ch.equalizing_removal`). A schedule is a path from $(0, 0)$,
    and the right amount is where the path first meets the curve (`ch.removal_crossings`):

    - **same number from each** ($y = x$, option 1's schedule): know's share falls quickly while
      think's barely rises, so they meet only once know has lost almost all its interrogatives;
    - **same fraction of each category** ($y/D_t = x/I_k$): the shares meet higher, but by then
      most of think's declaratives are gone too.

    On the right, the same curve as counts against the common share $p$, like the relabelling plot
    above: what each verb loses to meet at $p$, with the two schedules' meeting points and 50% marked.
    """)
    return


@app.cell
def _(category_counts, ch):
    removal_crossings = ch.removal_crossings(category_counts)
    removal_crossings.style.format({
        "know_interrog_removed": "{:,.0f}", "think_decl_removed": "{:,.0f}",
        **{c: "{:.1%}" for c in removal_crossings.columns if c.startswith(("share", "p_"))},
    })
    return (removal_crossings,)


@app.cell
def _(
    CACHE,
    ablation_plan,
    category_counts,
    ch,
    np,
    plt,
    removal_crossings,
    utils,
):
    _blue, _orange, _muted, _ink = "#2a78d6", "#eb6834", "#52514e", "#1d1c1a"
    _know, _think = category_counts.loc["know"], category_counts.loc["think"]
    _share = lambda v: v.interrogative / (v.declarative + v.interrogative)
    _comma = lambda v, _: f"{v:,.0f}"
    _fig, (_plane, _needed) = plt.subplots(1, 2, figsize=(11, 4.6))

    # the (x, y) plane: equal-share curve and the two schedules
    _curve = ch.equalizing_removal(category_counts, np.geomspace(_share(_think), _share(_know), 400))
    _plane.plot(_curve.know_interrog_removed, _curve.think_decl_removed, color=_ink, lw=2, label="equal interrogative shares")
    _x = np.linspace(0, _know.interrogative, 200)
    _paths = {"same number": (_x, _x, "-"), "same fraction": (_x, _x * _think.declarative / _know.interrogative, "--")}
    for _name, (_px, _py, _ls) in _paths.items():
        _keep = _py <= _think.declarative
        _plane.plot(_px[_keep], _py[_keep], color=_muted, lw=1.5, ls=_ls, label=f"schedule: {_name}")
    for _name, _row in removal_crossings.iterrows():
        _plane.plot(_row.know_interrog_removed, _row.think_decl_removed, "o", color=_ink, ms=6)
        _plane.annotate(f"{_name}: {_row.know_interrog_removed:,.0f} know, {_row.think_decl_removed:,.0f} think\nboth at {_row.p_interrog:.1%}",
                        (_row.know_interrog_removed, _row.think_decl_removed), xytext=(0.25, 0.76) if _name == "same fraction" else (0.5, 0.1),
                        textcoords="axes fraction", fontsize=8, arrowprops={"arrowstyle": "->", "color": _ink, "lw": 0.8})
    _n1 = ablation_plan.uses_changed.iloc[1]
    _plane.plot(_n1, _n1, "s", color=_blue, ms=5)
    _plane.annotate(f"option 1 ({_n1:,.0f} each)", (_n1, _n1), xytext=(-8, 6), textcoords="offset points", ha="right", color=_blue, fontsize=8)
    for _p, _label in ((0.5, "50%"), (0.05, "5%")):
        _pt = ch.equalizing_removal(category_counts, [_p]).iloc[0]
        _plane.plot(_pt.know_interrog_removed, _pt.think_decl_removed, ".", color=_muted)
        _plane.annotate(f"p = {_label}", (_pt.know_interrog_removed, _pt.think_decl_removed), xytext=(4, -10), textcoords="offset points", color=_muted, fontsize=7)
    _plane.set(xlabel="know + interrogative uses removed (x)", ylabel="think + declarative uses removed (y)",
               xlim=(0, _know.interrogative * 1.02), ylim=(0, _think.declarative * 1.02), title="where removal plans reach equal shares")
    _plane.xaxis.set_major_locator(plt.MaxNLocator(5))
    _plane.xaxis.set_major_formatter(_comma)
    _plane.yaxis.set_major_formatter(_comma)
    _plane.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0, 0.55))

    # removal: how many uses each verb must lose to meet at a common share p
    _r = ch.equalizing_removal(category_counts, np.linspace(_share(_think), _share(_know), 400))
    _needed.plot(_r.target_p_interrog, _r.think_decl_removed, color=_orange, lw=2, label="think: declaratives removed")
    _needed.plot(_r.target_p_interrog, _r.know_interrog_removed, color=_blue, lw=2, label="know: interrogatives removed")
    _needed.plot(_r.target_p_interrog, _r.total_removed, color=_muted, lw=1.5, ls="--", label="total removed")
    _half = ch.equalizing_removal(category_counts, [0.5]).iloc[0]
    _needed.axvline(0.5, color=_muted, lw=1.2)
    for _y, _c in ((_half.think_decl_removed, _orange), (_half.know_interrog_removed, _blue), (_half.total_removed, _muted)):
        _needed.plot(0.5, _y, "o", color=_c, ms=5)
    _needed.annotate(f"both 50%: know {_half.know_interrog_removed:,.0f} ({_half.share_of_know_removed:.0%} of its uses),\n"
                     f"think {_half.think_decl_removed:,.0f} ({_half.share_of_think_removed:.0%} of its uses)",
                     (0.5, _half.know_interrog_removed), xytext=(0.3, 0.05), textcoords="axes fraction", fontsize=8,
                     arrowprops={"arrowstyle": "->", "color": _muted, "lw": 0.8})
    for _name, _row in removal_crossings.iterrows():
        _needed.axvline(_row.p_interrog, color=_ink, lw=1, ls=":")
        _needed.plot(_row.p_interrog, _row.know_interrog_removed, "o", color=_ink, ms=5)
        _needed.annotate(f"{_name}: both {_row.p_interrog:.1%}", (_row.p_interrog, 0), xytext=(3, 4), textcoords="offset points", rotation=90, fontsize=7)
    _needed.set(xlim=(0, _share(_know) * 1.04), ylim=(0, _r.total_removed.max() * 1.12), xlabel="common interrogative share p (think and know)",
                ylabel="uses removed", title="removal: what each verb loses to meet at p")
    _needed.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    _needed.yaxis.set_major_formatter(_comma)
    _needed.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1, 0.42))
    for _ax in (_plane, _needed):
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.title.set_size(10)
    _fig.tight_layout()
    utils.save_figure(_fig, str(CACHE / "figures" / "childes_simultaneous_removal.png"))
    return


@app.cell
def _(mo):
    mo.md("""
    ## Samples for manual review

    Ten random think/know utterances per lemma and category
    """)
    return


@app.cell
def _(ch, think_know, utterances):
    ch.with_context(think_know.sample(frac=1, random_state=0).groupby(["lemma", "category"]).head(10), utterances).sort_values(["lemma", "category"])[["lemma", "category", "detail", "speaker_code", "text", "context"]]
    return


if __name__ == "__main__":
    app.run()


if __name__ == "__main__":
    app.run()
