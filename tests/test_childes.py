import pytest
import spacy

from scripts import childes as ch


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("en_core_web_md", exclude=["ner"])


@pytest.mark.slow
@pytest.mark.parametrize("text, category", [
    ("I don't know if it's raining .", "interrogative"),
    ("I'm trying to think whether we have a clothesline .", "interrogative"),
    ("I can't think what it's called .", "interrogative"),
    ("I think if you push it it will go .", "declarative"),
    ("I think when we're done we'll eat some biscuits .", "declarative"),
    ("I think what we should do is play outside .", "declarative"),
    ("I think so .", "so"),
    ("what do you think ?", "matrix_wh"),
    ("I don't know .", "none"),
])
def test_classify_complement(nlp, text, category):
    """Known answers, including declaratives whose complement opens with an adjunct or pseudo-cleft."""
    verbs, _ = ch.classify_texts([text], nlp)
    assert verbs.category.iloc[0] == category


def _gra(rows):
    import pandas as pd
    return pd.DataFrame(rows, columns=["utterance_id", "token_order", "gloss", "stem", "part_of_speech", "gra_index", "gra_head", "gra_relation"])


@pytest.mark.parametrize("rows, category, detail, negated", [
    # real %gra parse: i don't know whether it would work though
    ([(1, 1, "i", "i", "pron", 1, 4, "NSUBJ"), (1, 2, "don't", "do", "aux", 2, 4, "AUX"), (1, 3, "know", "know", "verb", 4, 0, "ROOT"),
      (1, 4, "whether", "whether", "sconj", 5, 8, "MARK"), (1, 5, "it", "it", "pron", 6, 8, "NSUBJ"), (1, 6, "would", "would", "aux", 7, 8, "AUX"),
      (1, 7, "work", "work", "verb", 8, 4, "CCOMP"), (1, 8, "though", "though", "adv", 9, 8, "ADVMOD")], "interrogative", "whether", True),
    # it's heads on raining across the clitic's index (4, no token row)
    ([(2, 1, "i", "i", "pron", 1, 2, "NSUBJ"), (2, 2, "think", "think", "verb", 2, 0, "ROOT"),
      (2, 3, "it's", "it", "pron", 3, 5, "NSUBJ"), (2, 4, "raining", "rain", "verb", 5, 2, "CCOMP")], "declarative", "zero", False),
    ([(3, 1, "i", "i", "pron", 1, 2, "NSUBJ"), (3, 2, "know", "know", "verb", 2, 0, "ROOT"),
      (3, 3, "about", "about", "adp", 3, 4, "CASE"), (3, 4, "it", "it", "pron", 4, 2, "OBL")], "PP", "about", False),
    ([(4, 1, "i", "i", "pron", 1, 2, "NSUBJ"), (4, 2, "think", "think", "verb", 2, 0, "ROOT"), (4, 3, "so", "so", "adv", 3, 2, "ADVMOD")], "so", "so", False),
])
def test_classify_gra(rows, category, detail, negated):
    """Known answers on %gra parses: wh/whether CCOMP, zero-that CCOMP, obl+case PP, so; negation on a don't aux."""
    verbs = ch.classify_gra(_gra(rows), set())
    assert (verbs.category.iloc[0], verbs.detail.iloc[0], verbs.negated.iloc[0]) == (category, detail, negated)


def _parse(uid, words):
    """%gra token rows from 'gloss/index>head:RELATION' words; every TARGET_FORMS form is tagged verb,
    and 'gloss=pos/...' gives any other word a part of speech (wants=verb, is=aux)."""
    rows = []
    for n, w in enumerate(words.split(), 1):
        gloss, rest = w.split("/")
        gloss, pos = gloss.split("=") if "=" in gloss else (gloss, None)
        index, rest = rest.split(">")
        head, relation = rest.split(":")
        is_verb = gloss in {f for fs in ch.TARGET_FORMS.values() for f in fs}
        stem = next((s for s, fs in ch.TARGET_FORMS.items() if gloss in fs), gloss) if is_verb else gloss
        rows.append((uid, n, gloss, stem, pos or ("verb" if is_verb else "x"), int(index), int(head), relation))
    return _gra(rows)


@pytest.mark.parametrize("words, category, detail, polar", [
    # a wh-word deep inside a declarative complement doesn't make it interrogative
    ("i/1>2:NSUBJ think/2>0:ROOT you/3>4:NSUBJ know/4>2:CCOMP what/5>4:OBJ this/6>7:NSUBJ is/7>5:ACL-RELCL", "declarative", "zero", False),
    # nor does a relative pronoun inside the object
    ("i/1>2:NSUBJ know/2>0:ROOT a/3>4:DET lady/4>2:OBJ who/5>6:NSUBJ swallowed/6>4:ACL-RELCL", "NP", "noun", False),
    ("do/1>3:AUX you/2>3:NSUBJ know/3>0:ROOT what/4>5:DET color/5>3:OBJ", "interrogative", "wh_noun_phrase", True),
    # the 's clitic (index 5) has no row: its dependents still reach think as a complement
    ("do/1>3:AUX you/2>3:NSUBJ think/3>0:ROOT there's/4>5:EXPL something/6>5:NSUBJ", "declarative", "zero", True),
    # what's keeps its clitic in %gra
    ("i/1>4:NSUBJ don't/2>4:AUX know/4>0:ROOT what's/5>7:NSUBJ next/7>4:CCOMP", "interrogative", "wh_clause", False),
    # a sluiced wh-adverb
    ("i/1>4:NSUBJ don't/2>4:AUX know/4>0:ROOT why/5>4:ADVMOD", "interrogative", "wh_bare", False),
    # an if-clause %gra calls advcl is a conditional, not an embedded question
    ("i/1>2:NSUBJ think/2>0:ROOT if/3>5:MARK you/4>5:NSUBJ turn/5>2:ADVCL it/6>5:OBJ", "none", "root", False),
    ("what/1>6:OBJ do/2>4:AUX you/3>4:NSUBJ think/4>0:ROOT that/5>6:NSUBJ is/6>4:CCOMP", "matrix_wh", "what", False),
])
def test_classify_gra_heuristics(words, category, detail, polar):
    """Known answers on (real) %gra parses for the opener, clitic, sluice, conditional and polar rules."""
    verbs = ch.classify_gra(_parse(9, words), set())
    assert (verbs.category.iloc[0], verbs.detail.iloc[0], verbs.polar.iloc[0]) == (category, detail, polar)


def test_classify_gra_skips_unparsed():
    """An utterance with a token missing its %gra annotation yields no verb rows."""
    rows = [(5, 1, "i", "i", "pron", 1, 2, "NSUBJ"), (5, 2, "know", "know", "verb", None, None, None)]
    assert ch.classify_gra(_gra(rows), set()).empty


@pytest.mark.parametrize("words, category, detail", [
    # the turn of phrase: a bare what/who right after an uninverted, unnegated 'you know' / 'I know'
    ("you/1>2:NSUBJ know/2>0:ROOT what/3>2:OBJ", "discourse", "you_know_what"),
    ("but/1>3:CC you/2>3:NSUBJ know/3>0:ROOT what/4>3:OBJ if/5>7:MARK you/6>7:NSUBJ put/7>3:ADVCL these/8>7:OBJ", "discourse", "you_know_what"),
    ("i/1>2:NSUBJ know/2>0:ROOT what/3>2:OBJ", "discourse", "i_know_what"),
    ("i/1>2:NSUBJ know/2>0:ROOT who/3>2:OBJ", "discourse", "i_know_who"),
    # subjectless root know what/why (know what? I'm gonna paint this)
    ("know/1>0:ROOT what/2>1:OBJ", "discourse", "know_what"),
    ("know/1>0:ROOT why/2>1:ADVMOD", "discourse", "know_why"),
    # but not subjectless know with an aux or a negation, or a who, or embedded
    ("don't/1>2:AUX know/2>0:ROOT why/3>2:ADVMOD", "interrogative", "wh_bare"),
    ("know/1>0:ROOT who/2>1:OBJ", "interrogative", "wh_bare"),
    ("i/1>2:NSUBJ think/2>0:ROOT know/3>2:CCOMP what/4>3:OBJ", "interrogative", "wh_bare"),
    # real embedded questions stay interrogative
    ("you/1>2:NSUBJ know/2>0:ROOT what/3>5:NSUBJ that/4>5:NSUBJ is/5>2:CCOMP", "interrogative", "wh_clause"),
    ("i/1>2:NSUBJ know/2>0:ROOT who/3>4:NSUBJ ate/4>2:CCOMP it/5>4:OBJ", "interrogative", "wh_clause"),
    # an embedded 'I know who' is a sluice
    ("i/1>2:NSUBJ think/2>0:ROOT i/3>4:NSUBJ know/4>2:CCOMP who/5>4:OBJ", "interrogative", "wh_bare"),
    ("do/1>3:AUX you/2>3:NSUBJ know/3>0:ROOT what/4>3:OBJ", "interrogative", "wh_bare"),
    ("i/1>3:NSUBJ don't/2>3:AUX know/3>0:ROOT what/4>3:OBJ", "interrogative", "wh_bare"),
    # a demonstrative after what is a cut-off embedded question the parse left unattached
    ("you/1>2:NSUBJ know/2>0:ROOT what/3>2:OBJ this/4>2:PARATAXIS", "interrogative", "wh_bare"),
])
def test_discourse_know(words, category, detail):
    """Discourse 'you/I know what/who' is its own category (post hoc); without post_hoc it stays a bare-wh interrogative."""
    know = lambda **kw: ch.classify_gra(_parse(8, words), set(), **kw).query("lemma == 'know'").iloc[0]
    assert (know().category, know().detail) == (category, detail)
    if category == "discourse":
        assert know(post_hoc=False).category == "interrogative"


@pytest.mark.parametrize("words, question, polar, polar_original", [
    # uninverted, question-typed: polar post hoc only
    ("you/1>2:NSUBJ know/2>0:ROOT what/3>6:OBJ the/4>5:DET weather/5>6:NSUBJ is/6>2:CCOMP", True, True, False),
    ("you/1>2:NSUBJ think/2>0:ROOT he/3>5:NSUBJ was/4>5:COP hungry/5>2:CCOMP", True, True, False),
    # the same words as a statement are not a question
    ("you/1>2:NSUBJ think/2>0:ROOT he/3>5:NSUBJ was/4>5:COP hungry/5>2:CCOMP", False, False, False),
    # inverted: polar either way
    ("do/1>3:AUX you/2>3:NSUBJ know/3>0:ROOT what/4>6:OBJ it/5>6:NSUBJ is/6>3:CCOMP", True, True, True),
    # a first-person declarative question asks about the complement
    ("i/1>2:NSUBJ think/2>0:ROOT it's/3>5:NSUBJ broken/5>2:CCOMP", True, False, False),
    # a matrix wh-question is not polar
    ("what/1>4:OBJ you/2>3:NSUBJ think/3>0:ROOT he/4>5:NSUBJ did/5>3:CCOMP", True, False, False),
    # an embedded verb in a question is not the polar matrix verb
    ("is/1>2:COP it/2>0:ROOT what/3>5:OBJ you/4>5:NSUBJ know/5>2:ACL-RELCL", True, False, False),
])
def test_uninverted_polar(words, question, polar, polar_original):
    """A question-typed utterance whose root mental verb follows its subject is polar post hoc (you know what the weather is?)."""
    tokens = _parse(7, words)
    questions = {7} if question else set()
    assert ch.classify_gra(tokens, questions).polar.iloc[0] == polar
    assert ch.classify_gra(tokens, questions, post_hoc=False).polar.iloc[0] == polar_original


def test_classify_gra_drops_retraced():
    """A retraced word (no part of speech, no %gra: i think [/] i think it's raining) is left out
    and the rest of the utterance is classified; post_hoc=False skips the utterance as before."""
    rows = [(6, 1, "i", "", "", None, None, None), (6, 2, "think", "", "", None, None, None),
            (6, 3, "i", "i", "pron", 1, 2, "NSUBJ"), (6, 4, "think", "think", "verb", 2, 0, "ROOT"),
            (6, 5, "it's", "it", "pron", 3, 5, "NSUBJ"), (6, 6, "raining", "rain", "verb", 5, 2, "CCOMP")]
    verbs = ch.classify_gra(_gra(rows), set())
    assert list(verbs.category) == ["declarative"]
    assert ch.classify_gra(_gra(rows), set(), post_hoc=False).empty
    assert ch.retraced_positions(_gra(rows)) == {6: frozenset({0, 1})}
    assert ch.cait_input("i think i think it's raining", "declarative", frozenset({0, 1})) == ["I", "think", "it", "'s", "raining", "."]


def _table():
    import pandas as pd
    return pd.DataFrame({"declarative": [17_000, 78_000], "interrogative": [42_000, 900], "total": [120_000, 111_000]}, index=["know", "think"])


def test_ablation_options():
    """Each option reaches its target: know's I = D after option 1 (both verbs lose the same
    number), and think's / know's interrogative share matches the other verb's after 2 / 3."""
    import pytest as _pytest
    o = ch.ablation_options(_table())
    one, two, three, observed = o.iloc[1], o.iloc[2], o.iloc[3], o.iloc[0]
    assert one.know_p_interrog == 0.5 and one.uses_changed == 25_000
    assert observed.know_total - one.know_total == observed.think_total - one.think_total == 25_000
    assert two.think_p_interrog == _pytest.approx(observed.know_p_interrog, abs=1e-4)
    assert three.know_p_interrog == _pytest.approx(observed.think_p_interrog, abs=1e-4)
    # relabelling keeps each verb's total and clausal count
    assert two.think_total == observed.think_total and three.know_total == observed.know_total


def test_equalizing_removal():
    """After the computed removals both verbs have the target share; at think's own share know
    alone is ablated, and at know's own share think alone."""
    import numpy as np
    import pytest as _pytest
    table = _table()
    k, t = table.loc["know"], table.loc["think"]
    p_t, p_k = t.interrogative / (t.declarative + t.interrogative), k.interrogative / (k.declarative + k.interrogative)
    r = ch.equalizing_removal(table, [p_t, 0.3, p_k])
    for row in r.itertuples():
        assert (k.interrogative - row.know_interrog_removed) / (k.declarative + k.interrogative - row.know_interrog_removed) == _pytest.approx(row.target_p_interrog)
        assert t.interrogative / (t.declarative - row.think_decl_removed + t.interrogative) == _pytest.approx(row.target_p_interrog)
    assert np.allclose([r.think_decl_removed[0], r.know_interrog_removed[2]], 0, atol=1e-6)


def test_removal_crossings():
    """At each schedule's crossing both verbs have the same interrogative share, and the
    same-number schedule removes equal counts, the same-fraction one equal shares of each category."""
    import pytest as _pytest
    table = _table()
    k, t = table.loc["know"], table.loc["think"]
    for name, row in ch.removal_crossings(table).iterrows():
        think_p = t.interrogative / (t.declarative - row.think_decl_removed + t.interrogative)
        assert think_p == _pytest.approx(row.p_interrog)
        assert 0 < row.know_interrog_removed < k.interrogative
    same_n, same_f = ch.removal_crossings(table).loc["same number"], ch.removal_crossings(table).loc["same fraction"]
    assert same_n.know_interrog_removed == _pytest.approx(same_n.think_decl_removed)
    assert same_f.share_of_know_interrog == _pytest.approx(same_f.share_of_think_decl)


def test_parallel_relabelling():
    """After the relabelling both verbs have the target share and keep their clausal counts; the
    endpoints are options 3 (think untouched) and 2 (know untouched); at the even p both counts match."""
    import pytest as _pytest
    table = _table()
    k, t = table.loc["know"], table.loc["think"]
    p_t, p_k = t.interrogative / (t.declarative + t.interrogative), k.interrogative / (k.declarative + k.interrogative)
    even = ch.parallel_relabelling_even(table)
    r = ch.parallel_relabelling(table, [p_t, 0.5, even, p_k])
    for row in r.itertuples():
        assert (t.interrogative + row.think_decl_relabelled) / (t.declarative + t.interrogative) == _pytest.approx(row.target_p_interrog)
        assert (k.interrogative - row.know_interrog_relabelled) / (k.declarative + k.interrogative) == _pytest.approx(row.target_p_interrog)
    options = ch.ablation_options(table)
    assert r.know_interrog_relabelled[0] == _pytest.approx(options.uses_changed.iloc[3], abs=1) and r.think_decl_relabelled[0] == _pytest.approx(0)
    assert r.think_decl_relabelled[3] == _pytest.approx(options.uses_changed.iloc[2], abs=1) and r.know_interrog_relabelled[3] == _pytest.approx(0)
    assert r.think_decl_relabelled[2] == _pytest.approx(r.know_interrog_relabelled[2])


def test_augmentation_crossing():
    """At the closed-form crossing, augmented think's ratio equals know's observed ratio."""
    import pandas as pd
    table = pd.DataFrame(
        {"declarative": [100, 900], "interrogative": [300, 10], "total": [500, 1000]}, index=["know", "think"]
    )
    m = ch.augmentation_crossing(table)
    ratio = ch.augmentation_sweep(table, [m]).think_decl_per_interrog.iloc[0]
    assert ratio == pytest.approx(100 / 300)
    assert m == pytest.approx((900 * 3 - 10) / 300)


@pytest.mark.parametrize("words, category, detail", [
    # pseudo-clefts under think (real %gra parses): a what-clause subject, then a copula with more after it
    ("i=pron/1>2:NSUBJ think/2>0:ROOT what=pron/3>7:NSUBJ you=pron/4>5:NSUBJ need=verb/5>3:ACL-RELCL is=aux/6>7:COP "
     "jess=propn/7>2:CCOMP in=adp/8>10:CASE the=det/9>10:DET van=noun/10>7:NMOD", "declarative", "pseudo_cleft"),
    ("well=intj/1>3:DISCOURSE i=pron/2>3:NSUBJ think/3>0:ROOT what=pron/4>9:NSUBJ-OUTER happened=verb/5>4:ACL-RELCL "
     "was=aux/6>9:COP that=sconj/7>9:MARK you=pron/8>9:NSUBJ put=verb/9>3:CCOMP", "declarative", "pseudo_cleft"),
    ("and=cconj/1>3:CC i=pron/2>3:NSUBJ think/3>0:ROOT what=pron/4>12:NSUBJ he's=pron/5>7:NSUBJ holding=verb/7>4:ACL-RELCL "
     "up=adp/8>7:COMPOUND-PRT is=aux/9>12:COP maybe=adv/10>12:ADVMOD his=pron/11>12:NMOD-POSS helmet=noun/12>3:CCOMP",
     "declarative", "pseudo_cleft"),
    # the copula is the what-clause's own: an embedded question
    ("I/1>2:NSUBJ think/2>0:ROOT what/3>5:ATTR it/4>5:NSUBJ is=aux/5>2:CCOMP", "interrogative", "wh_clause"),
    ("I/1>2:NSUBJ think/2>0:ROOT what/3>5:ATTR it/4>5:NSUBJ is=aux/5>2:CCOMP now/6>5:ADVMOD", "interrogative", "wh_clause"),
    # a copula that opens a new question, or one too far away, is not the cleft's
    ("i=pron/1>2:NSUBJ think/2>0:ROOT what=pron/3>5:OBJ you=pron/4>5:NSUBJ have=verb/5>2:CCOMP is=aux/6>2:PARATAXIS there=pron/7>6:EXPL",
     "interrogative", "wh_clause"),
    # no copula after the what-clause
    ("I/1>2:NSUBJ think/2>0:ROOT what/3>5:OBJ he/4>5:NSUBJ wants=verb/5>2:CCOMP", "interrogative", "wh_clause"),
    # know is left alone
    ("i=pron/1>2:NSUBJ know/2>0:ROOT what=pron/3>7:NSUBJ you=pron/4>5:NSUBJ need=verb/5>3:ACL-RELCL is=aux/6>7:COP "
     "jess=propn/7>2:CCOMP", "interrogative", "wh_clause"),
])
def test_pseudo_cleft(words, category, detail):
    """A pseudo-cleft under think is declarative post hoc; without post_hoc it stays a wh-clause."""
    lemma = "know" if " know/" in words else "think"
    row = lambda **kw: (lambda d: d[d.lemma == lemma].iloc[0])(ch.classify_gra(_parse(9, words), set(), **kw))
    assert (row().category, row().detail) == (category, detail)
    if detail == "pseudo_cleft":
        assert row(post_hoc=False).category == "interrogative"
