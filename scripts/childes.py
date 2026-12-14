"""Eng-NA/Eng-UK CHILDES (childes-db 2026.1 on Redivis): loading, vocabulary
frequency and same-tag alternatives, and spaCy classification of think/know complements."""

import collections
import itertools
import os
import re

import numpy as np
import pandas as pd

REDIVIS_OWNER, REDIVIS_DATASET = "datapages", "childes_db:b6q6:v1_4"  # childes-db 2026.1
COLLECTIONS = ("Eng-NA", "Eng-UK")
# mental-state verbs, each with the complements it is usually described as taking: responsive (declarative and interrogative), rogative (interrogative only),
# anti-rogative (declarative only); `mean` is left unclassed
VERB_CLASSES = {
    "know": "responsive", "remember": "responsive", "forget": "responsive", "guess": "responsive",
    "understand": "responsive", "learn": "responsive", "notice": "responsive", "figure": "responsive",
    "decide": "responsive", "realize": "responsive",
    "wonder": "rogative",
    "think": "anti-rogative", "believe": "anti-rogative", "suppose": "anti-rogative", "hope": "anti-rogative",
    "wish": "anti-rogative", "imagine": "anti-rogative", "pretend": "anti-rogative", "bet": "anti-rogative",
    "expect": "anti-rogative", "dream": "anti-rogative", "reckon": "anti-rogative", "doubt": "anti-rogative",
    "mean": "other",
}
# %mor stem -> surface forms, for matching glosses
TARGET_FORMS = {
    "know": ("know", "knows", "knew", "known", "knowing"),
    "remember": ("remember", "remembers", "remembered", "remembering"),
    "forget": ("forget", "forgets", "forgot", "forgotten", "forgetting"),
    "guess": ("guess", "guesses", "guessed", "guessing"),
    "understand": ("understand", "understands", "understood", "understanding"),
    "learn": ("learn", "learns", "learned", "learnt", "learning"),
    "notice": ("notice", "notices", "noticed", "noticing"),
    "figure": ("figure", "figures", "figured", "figuring"),
    "decide": ("decide", "decides", "decided", "deciding"),
    "realize": ("realize", "realizes", "realized", "realizing"),
    "wonder": ("wonder", "wonders", "wondered", "wondering"),
    "think": ("think", "thinks", "thinking", "thought"),
    "believe": ("believe", "believes", "believed", "believing"),
    "suppose": ("suppose", "supposes", "supposed", "supposing"),
    "hope": ("hope", "hopes", "hoped", "hoping"),
    "wish": ("wish", "wishes", "wished", "wishing"),
    "imagine": ("imagine", "imagines", "imagined", "imagining"),
    "pretend": ("pretend", "pretends", "pretended", "pretending"),
    "bet": ("bet", "bets", "betting"),
    "expect": ("expect", "expects", "expected", "expecting"),
    "dream": ("dream", "dreams", "dreamed", "dreamt", "dreaming"),
    "reckon": ("reckon", "reckons", "reckoned", "reckoning"),
    "doubt": ("doubt", "doubts", "doubted", "doubting"),
    "mean": ("mean", "means", "meant", "meaning"),
}
WH_WORDS = frozenset({"who", "whom", "whose", "what", "which", "where", "when", "why", "how"})
WHETHER_WORDS = frozenset({"whether", "if"})
# CHILDES codes for unintelligible (xxx), unphonologized (yyy) and untranscribed (www) speech
PLACEHOLDERS = frozenset({"xxx", "yyy", "www"})
# benchmark embedded_type names, plus CHILDES-only categories
# %mor features that depend on the utterance rather than the word: case, subject agreement, mood
# TODO: add explanation here of what each of these mean
CONTEXT_FEATURES = frozenset({"Nom", "Acc", "Gen", "Dat", "S", "S1", "S2", "S3", "P", "P1", "P2", "P3", "Ind", "irr"})
CATEGORIES = ("declarative", "interrogative", "NP", "PP", "so", "infinitival", "matrix_wh", "left_clause", "discourse", "none")


def _collection_filter():
    return "collection_name IN (" + ", ".join(f"'{c}'" for c in COLLECTIONS) + ")"


def query_cached(sql, path):
    """Run `sql` against childes-db on Redivis once and cache the result as parquet at `path`."""
    if not os.path.exists(path):
        import pyarrow.parquet as pq
        import redivis

        table = redivis.organization(REDIVIS_OWNER).dataset(REDIVIS_DATASET).query(sql).to_arrow_table()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pq.write_table(table, path)
    return pd.read_parquet(path)


def load_utterances(cache_dir):
    """Every Eng-NA/Eng-UK utterance, one row each: gloss plus speaker, position in its
    transcript, age, and corpus metadata."""
    sql = (
        "SELECT id, gloss, type, speaker_code, speaker_role, utterance_order, target_child_age, "
        f"collection_name, corpus_name, transcript_id, num_tokens FROM utterance WHERE {_collection_filter()}"
    )
    return query_cached(sql, os.path.join(cache_dir, "childes_eng_utterances.parquet"))


def load_token_tags(cache_dir):
    """(gloss, part_of_speech, suffix, count) over Eng-NA/Eng-UK tokens, from the CHILDES %mor tier."""
    sql = (
        "SELECT LOWER(gloss) AS gloss, part_of_speech, suffix, COUNT(*) AS count FROM token "
        f"WHERE {_collection_filter()} GROUP BY 1, 2, 3"
    )
    return query_cached(sql, os.path.join(cache_dir, "childes_eng_token_tags.parquet"))


def load_verb_stems(cache_dir):
    """(stem, count) over Eng-NA/Eng-UK tokens tagged verb on the %mor tier, so inflected forms
    count toward their stem (knows/knew -> know)."""
    sql = (
        "SELECT LOWER(stem) AS stem, COUNT(*) AS count FROM token "
        f"WHERE part_of_speech = 'verb' AND {_collection_filter()} GROUP BY 1"
    )
    return query_cached(sql, os.path.join(cache_dir, "childes_eng_verb_stems.parquet"))


def load_target_tokens(cache_dir):
    """Every token, with its %gra index, head and relation, of the Eng-NA/Eng-UK utterances
    that have a TARGET_FORMS stem tagged verb on the %mor tier."""
    stems = ", ".join(f"'{s}'" for s in TARGET_FORMS)
    target = f"SELECT utterance_id FROM token WHERE LOWER(stem) IN ({stems}) AND part_of_speech = 'verb' AND {_collection_filter()}"
    sql = (
        "SELECT utterance_id, token_order, LOWER(gloss) AS gloss, LOWER(stem) AS stem, part_of_speech, "
        f"gra_index, gra_head, gra_relation FROM token WHERE {_collection_filter()} AND utterance_id IN ({target})"
    )
    return query_cached(sql, os.path.join(cache_dir, "childes_mental_verb_tokens.parquet"))


def load_lemma_counts(cache_dir):
    """(lemma, count) over every Eng-NA/Eng-UK morpheme on the token_morpheme tier, stems and
    clitics alike (so "it's" counts toward both it and be)."""
    sql = f"SELECT LOWER(lemma) AS lemma, COUNT(*) AS count FROM token_morpheme WHERE {_collection_filter()} GROUP BY 1"
    return query_cached(sql, os.path.join(cache_dir, "childes_eng_lemma_counts.parquet"))


def load_gloss_lemmas(cache_dir):
    """(gloss, lemma, count): how often each token gloss has each lemma on its stem morpheme."""
    sql = (
        "SELECT LOWER(t.gloss) AS gloss, LOWER(m.lemma) AS lemma, COUNT(*) AS count FROM token t "
        "JOIN token_morpheme m ON m.token_id = t.id AND m.type = 'stem' "
        f"WHERE {_collection_filter().replace('collection_name', 't.collection_name')} GROUP BY 1, 2"
    )
    return query_cached(sql, os.path.join(cache_dir, "childes_eng_gloss_lemmas.parquet"))


def tokens(gloss):
    """Lowercased whitespace tokens of a CHILDES gloss, without xxx/yyy/www."""
    return [t for t in gloss.lower().split() if t not in PLACEHOLDERS]


def word_counts(glosses):
    """Counter word -> occurrences over an iterable of glosses."""
    return collections.Counter(itertools.chain.from_iterable(tokens(g) for g in glosses))


def phrase_counts(glosses, phrases):
    """{phrase: whole-word occurrences across glosses} for multiword phrases (lowercased), from one
    pass over each gloss's n-grams of the phrases' lengths."""
    wanted = {tuple(p.split()) for p in phrases}
    sizes = {len(p) for p in wanted}
    found = collections.Counter()
    for gloss in glosses:
        words = tokens(gloss)
        for n in sizes:
            for i in range(len(words) - n + 1):
                if tuple(words[i:i + n]) in wanted:
                    found[" ".join(words[i:i + n])] += 1
    return {p: found[p] for p in phrases}



def word_tags(token_tags):
    """word -> its most frequent tag: part of speech plus its word-level features, without
    CONTEXT_FEATURES (e.g. 'keys' -> 'noun-Plur', 'stashed' -> 'verb-Fin Past')."""
    tagged = token_tags.dropna(subset=["part_of_speech"]).query("part_of_speech != ''")
    features = [" ".join(f for f in str(x or "").split() if f not in CONTEXT_FEATURES) for x in tagged.suffix]
    tag = tagged.part_of_speech + pd.Series([f"-{f}" if f else "" for f in features], index=tagged.index)
    best = tagged.assign(tag=tag).groupby(["gloss", "tag"])["count"].sum().reset_index()
    best = best.sort_values("count", ascending=False).drop_duplicates("gloss")
    return dict(zip(best.gloss, best.tag))


def _unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def alternatives(words, tags, counts, nlp, threshold, k=8):
    """{word: k most vector-similar CHILDES words with the same %mor tag and count >= threshold}.
    An unattested word takes the tag of its most similar attested word."""
    pool = [w for w, c in counts.items() if c >= threshold and w in tags and nlp.vocab[w].vector_norm > 0]
    pool_vectors = _unit(np.stack([nlp.vocab[w].vector for w in pool]))
    pool_tags = np.array([tags[w] for w in pool])
    result = {}
    for word in words:
        sims = pool_vectors @ _unit(nlp.vocab[word].vector[None])[0]
        tag = tags[word] if word in tags else pool_tags[np.argmax(sims)]
        order = [i for i in np.argsort(-sims) if pool_tags[i] == tag and pool[i] != word][:k]
        result[word] = (tag, [pool[i] for i in order])
    return result


def parser_input(gloss, utterance_type):
    """CHILDES gloss -> spaCy input: drop xxx/yyy/www, capitalize 'i', and end with '?' for
    question-type utterances and '.' otherwise (CHILDES glosses carry no punctuation)."""
    words = [("I" + t[1:]) if t == "i" or t.startswith("i'") else t for t in tokens(gloss)]
    return " ".join(words) + (" ?" if "question" in str(utterance_type) else " .")


def _in_inner_clause(token, clause):
    """True if `token` sits in an adverbial or subject clause inside `clause`, as 'if' does in
    'think [[if you push it] it will go]' and 'what' in 'think [[what we should do] is play]'."""
    for node in itertools.chain([token], token.ancestors):
        if node == clause:
            return False
        if node.dep_ in ("advcl", "csubj"):
            return True
    raise ValueError(f"{token!r} is not inside {clause!r}")


# dependents passed over when finding the word that opens a clause: fillers, conjunctions,
# vocatives, and the clause head's own non-wh adverbs (know [exactly what...], think [maybe you...])
_OPENER_SKIP = frozenset({"discourse", "intj", "reparandum", "cc", "punct", "vocative"})


def _word(token):
    """`token` lowercased, without a clitic: %gra keeps what's and that's whole."""
    return re.sub(r"'(s|re|ll|ve|d|m)$", "", token.lower_)


def _opener(clause):
    """The word that opens `clause`: its first word, past any _OPENER_SKIP dependent."""
    words = sorted(clause.subtree, key=lambda t: t.i)
    skip = lambda t: t.dep_ in _OPENER_SKIP or (t.dep_ == "advmod" and t.head == clause and t.lower_ not in WH_WORDS)
    return next((t for t in words if not skip(t)), words[0])


def _matrix_wh(verb):
    """The first wh-word left of `verb` in its subtree, unless it sits in a clause attached
    leftward (where is it [I don't know]); None if there is none."""
    left = [c for c in verb.children if c.i < verb.i and c.dep_ in ("ccomp", "parataxis", "advcl")]
    wh = next((t for t in verb.subtree if t.i < verb.i and _word(t) in WH_WORDS), None)
    return None if wh is None or any(wh in c.subtree for c in left) else wh


def is_question_type(utterance_type):
    """True for the CHILDES utterance types that end in a question mark (question, trail off question, ...)."""
    return "question" in str(utterance_type)


def is_matrix_polar(verb, question, post_hoc=True):
    """True if `verb` heads a polar (yes/no) question with no matrix wh-word before it (what do
    you know): an auxiliary precedes its subject (do you know, can't you think), or, post hoc,
    `question` (the utterance is question-typed) and `verb` is the utterance's root with a
    second-person subject before it (you know what the weather is?, you think he was still
    hungry?). A first-person 'I think it's broken, isn't it?' asks about the complement, not the verb."""
    subjects = [c for c in verb.children if c.dep_.startswith("nsubj")]
    inverted = bool(subjects) and any(c.dep_.startswith("aux") and c.i < subjects[0].i for c in verb.children)
    intonation = (post_hoc and question and bool(subjects) and subjects[0].i < verb.i and subjects[0].lower_ in ("you", "ya")
                  and verb.head is None)
    return (inverted or intonation) and _matrix_wh(verb) is None


_DEMONSTRATIVES = frozenset({"this", "that", "these", "those", "dis", "dat"})


def _discourse_know(verb):
    """'you_know_what', 'i_know_who', 'know_why' etc. for 'know what/who' as a turn of phrase (you
    know what? / but you know what, if you put these together / I know what, let's play cards /
    know what? I'm gonna paint this), else None: a bare wh-word right after an uninverted,
    unnegated know whose subject is 'you' (what or who), 'I' with know the utterance's root (what or
    who; I think I know who is a sluice), or absent with know the utterance's root (what or why), with no
    dependents of its own, no clause of know's after it, and no demonstrative right after it (a
    parse often leaves 'you know what this [is]' / 'what that's' unattached). 'you know what that
    is', 'I don't know what' and 'do you know what it is' are not it. The 'you know what' case was
    checked on 2,000 tokens judged blind (2026-11-16): 98% of the tokens it relabels are the turn of phrase."""
    if verb.lower_ != "know":
        return None
    subjects = [c for c in verb.children if c.dep_.startswith("nsubj")]
    if subjects:
        if len(subjects) != 1 or subjects[0].lower_ not in ("you", "ya", "i") or subjects[0].i != verb.i - 1:
            return None
        if subjects[0].lower_ == "i" and verb.head is not None:
            return None
        subject, words = ("i" if subjects[0].lower_ == "i" else "you"), ("what", "who")
    else:
        if verb.head is not None:
            return None
        subject, words = None, ("what", "why")
    if any(c.dep_.startswith("aux") or c.dep_ == "neg" or c.lower_ in ("not", "never") or c.lower_.endswith("n't") for c in verb.children):
        return None
    wh = next((c for c in verb.children if c.i == verb.i + 1), None)
    if wh is None or _word(wh) not in words or wh.children:
        return None
    if any(c.dep_ in ("ccomp", "xcomp") and c.i > wh.i for c in verb.children):
        return None
    root = verb
    while root.head is not None:
        root = root.head
    following = next((t for t in sorted(root.subtree, key=lambda t: t.i) if t.i > wh.i), None)
    if following is not None and _word(following) in _DEMONSTRATIVES:
        return None
    return f"{subject + '_' if subject else ''}know_{_word(wh)}"


_COPULAS = frozenset({"is", "was", "are", "were"})
# words passed over before a pseudo-cleft's what (I think [maybe what you need is...])
_CLEFT_SKIP = frozenset({"maybe", "probably", "actually", "really", "just", "perhaps", "um", "uh", "like", "well", "so"})


def _pseudo_cleft(verb):
    """True if `verb` is think and what follows it is a pseudo-cleft, a declarative whose subject is
    a what-clause: I think [what he's holding up is his helmet], I think [what happened was that...].
    What comes first after the verb (past a filler or an adverb like maybe), then a copula
    (is/was/are/were) within 10 words, with a verb or auxiliary between it and what (so the copula
    isn't the what-clause's own: think [what it is] is an embedded question) and a word other than
    'there' after it (think [what else you have] is there anything... starts a new question)."""
    if verb.lemma_ != "think":
        return False
    root = verb
    while root.head is not None:
        root = root.head
    words = [t for t in sorted(root.subtree, key=lambda t: t.i) if t.i > verb.i and t.dep_ not in ("clitic", "punct") and t.pos_.upper() != "PUNCT"]
    while words and words[0].lower_ in _CLEFT_SKIP:
        words = words[1:]
    if not words or _word(words[0]) != "what":
        return False
    verbish = lambda t: t.pos_.upper() in ("VERB", "AUX") or bool(re.search(r"'(s|re|ll|d|ve|m)$", t.lower_))
    seen_verb = words[0].lower_ != "what"  # what's carries its own auxiliary
    for k, t in enumerate(words[1:11], start=1):
        if t.lower_ in _COPULAS and seen_verb and k + 1 < len(words) and words[k + 1].lower_ != "there":
            return True
        seen_verb = seen_verb or verbish(t)
    return False


def classify_complement(verb, post_hoc=True):
    """(category, detail) for a mental verb token's complement; category is in CATEGORIES.
    Only dependents whose span lies right of the verb count as complements. A clause is
    interrogative only if a wh-word or whether/if opens it: a wh-word deeper inside (think
    [you know what this is]) or inside an object's relative clause (know [a lady who...])
    doesn't count, and an if-clause that is an adverbial, or is followed by the clause it
    conditions (think [if you said it] [would he know]), is a conditional. post_hoc adds the
    fix found by comparing with the human annotations: discourse 'you/I know what/who' and
    subjectless 'know what/why' (_discourse_know) are their own category, discourse, not bare-wh
    interrogatives; and a pseudo-cleft under think (I think [what you need is a nap]) is
    declarative, not a wh-clause (_pseudo_cleft)."""
    discourse = _discourse_know(verb) if post_hoc else None
    if discourse:
        return "discourse", discourse
    if post_hoc and _pseudo_cleft(verb):
        return "declarative", "pseudo_cleft"
    right = [c for c in verb.children if c.i > verb.i and c.left_edge.i > verb.i]
    for dep in ("ccomp", "xcomp", "advcl"):
        for clause in (c for c in right if c.dep_ == dep):
            opener = _opener(clause)
            word = _word(opener)
            if word in WHETHER_WORDS | WH_WORDS and _in_inner_clause(opener, clause):
                return "declarative", "adjunct_first"
            if word == "if" and dep == "advcl":
                continue
            if word == "if" and any(c.i > clause.i and c.dep_ in ("ccomp", "parataxis", "conj") for c in right):
                return "declarative", "adjunct_first"
            if word in WHETHER_WORDS:
                return "interrogative", word
            # a wh-word opens the clause, or is %gra's object of the verb just before it (know [what] [is])
            if word in WH_WORDS or any(c.dep_ in ("dobj", "obj", "dep") and _word(c) in WH_WORDS and c.i < clause.i for c in right):
                return "interrogative", "wh_infinitive" if dep == "xcomp" else "wh_clause"
            if dep == "ccomp":
                return "declarative", "that" if word == "that" and opener.dep_ == "mark" else "zero"
            if dep == "xcomp":
                return "infinitival", "to"
    for child in right:
        if child.lower_ == "so" and child.dep_ in ("advmod", "dobj", "obj", "ccomp"):
            return "so", "so"
        if child.dep_ in ("dobj", "obj"):
            if _word(child) in WH_WORDS:
                return "interrogative", "wh_object" if any(True for _ in child.children) else "wh_bare"
            # a wh-determiner opening the object (know [which one], [how many cars]), not an
            # exclamative (think [what a pretty girl])
            edge = child.left_edge
            if _word(edge) in WH_WORDS and child in list(edge.ancestors)[:2] and not any(c.lower_ in ("a", "an") for c in child.children):
                return "interrogative", "wh_noun_phrase"
            return "NP", "pronoun" if child.pos_ == "PRON" else "noun"
        # %gra attaches a sluiced wh-adverb as advmod (I don't know [why])
        if child.dep_ == "advmod" and _word(child) in WH_WORDS and not child.children:
            return "interrogative", "wh_bare"
        if child.dep_ == "prep":
            return "PP", child.lower_
        # UD (%gra) attaches the noun as obl, with the preposition as its case dependent
        case = next((c for c in child.children if c.dep_ == "case"), None) if child.dep_ == "obl" else None
        if case is not None:
            return "PP", case.lower_
    wh = _matrix_wh(verb)
    if wh is not None:
        return "matrix_wh", _word(wh)
    left = [c for c in verb.children if c.i < verb.i and c.dep_ in ("ccomp", "parataxis", "advcl")]
    if left:
        left_wh = any(t.i < verb.i and _word(t) in WH_WORDS for t in verb.subtree)
        return "left_clause", "wh" if left_wh else "clause"
    return "none", verb.dep_


def verb_features(verb):
    """Subject and negation of a verb token: (subject lowercased or '', negated)."""
    subject = next((c.lower_ for c in verb.children if c.dep_ in ("nsubj", "nsubjpass")), "")
    # %gra keeps n't on its auxiliary ('don't' is one aux token) and labels not/never advmod
    return subject, any(c.dep_ == "neg" or c.lower_ in ("not", "never") or c.lower_.endswith("n't") for c in verb.children)


class GraToken:
    """One %gra token, with the attributes of a spaCy token that classify_complement and
    verb_features read. dep_ is the UD relation lowercased, without its subtype
    (NSUBJ-PASS -> nsubj); a head that is a clitic with no token row of its own leaves head None."""

    def __init__(self, i, lower_, lemma_, pos_, dep_):
        self.i, self.lower_, self.lemma_, self.pos_, self.dep_ = i, lower_, lemma_, pos_, dep_
        self.head, self.children = None, []

    def __repr__(self):
        return f"GraToken({self.i}, {self.lower_!r}, {self.dep_!r})"

    @property
    def subtree(self):
        yield self
        for child in self.children:
            yield from child.subtree

    @property
    def left_edge(self):
        return min(self.subtree, key=lambda t: t.i)

    @property
    def ancestors(self):
        node, seen = self.head, {self.i}
        while node is not None:
            if node.i in seen:
                raise ValueError(f"cycle in %gra parse at {node!r}")
            seen.add(node.i)
            yield node
            node = node.head


def _gra_nodes(indices, glosses, stems, tags, relations, heads):
    """{gra_index: GraToken} from one utterance's parallel %gra columns. CHILDES gives a clitic
    (the 's of there's) a %gra index of its own but no token row, so a dependent whose head is a
    clitic would be cut off with it ('think [there's something]' would lose its complement).
    Each such clitic becomes a GraToken (relation 'clitic') attached as ccomp to the nearest
    verb before its host, when every word in between belongs to the clitic's subtree (so a
    relative clause stays put: 'know the guy [that's here]'); advcl instead if a subordinator
    other than that/if/whether marks it ('think [because it's raining]')."""
    nodes = {i: GraToken(i, g, s, str(t).upper(), r.lower().split("-")[0]) for i, g, s, t, r in zip(indices, glosses, stems, tags, relations)}
    for i, h in zip(indices, heads):
        if h != 0 and h not in nodes:
            nodes[h] = GraToken(h, "'" + nodes[h - 1].lower_.rsplit("'", 1)[-1] if h - 1 in nodes else "", "", "AUX", "clitic")
    for i, h in zip(indices, heads):
        node, head = nodes[i], nodes.get(h)
        if head is not None and head is not node:
            node.head = head
            head.children.append(node)
    for node in nodes.values():
        node.children.sort(key=lambda t: t.i)
    for clitic in [n for n in nodes.values() if n.dep_ == "clitic"]:
        host = nodes.get(clitic.i - 1)
        verb = next((nodes[j] for j in range(clitic.i - 2, 0, -1) if j in nodes and nodes[j].pos_ == "VERB"), None)
        if host is None or verb is None:
            continue
        span = {t.i for t in clitic.subtree}
        if verb.i not in span and all(j in span or j not in nodes for j in range(verb.i + 1, host.i)):
            marks = {c.lower_ for c in clitic.children if c.dep_ == "mark"}
            clitic.dep_ = "advcl" if marks - {"that", "if", "whether"} else "ccomp"
            clitic.head = verb
            verb.children = sorted(verb.children + [clitic], key=lambda t: t.i)
    return nodes


def gra_tree(rows):
    """{gra_index: GraToken} for one utterance's token rows (load_target_tokens columns)."""
    return _gra_nodes(rows.gra_index.astype(int).tolist(), rows.gloss.tolist(), rows.stem.tolist(),
                      rows.part_of_speech.tolist(), rows.gra_relation.tolist(), rows.gra_head.astype(int).tolist())


COLUMNS = ["id", "lemma", "form", "category", "detail", "subject", "negated", "polar"]


def _verb_row(verb, question, post_hoc=True):
    """category, detail, subject, negated, polar for one verb token in a (question-typed or not) utterance."""
    return (*classify_complement(verb, post_hoc), *verb_features(verb), is_matrix_polar(verb, question, post_hoc))


def is_retraced(tokens):
    """Mask of `tokens` rows (load_target_tokens) for the words the %mor tier leaves out: CHAT
    repetitions, retracings and fillers (I think [/] I think, went [/] went), which childes-db
    keeps as tokens with no part of speech and no %gra. %gra parses the utterance without them."""
    return tokens.gra_index.isna() & tokens.part_of_speech.fillna("").eq("") & ~tokens.gloss.isin(PLACEHOLDERS)


def retraced_positions(tokens):
    """{utterance id: frozenset of 0-based positions of its retraced words in its gloss}; childes-db
    token_order numbers an utterance's gloss words from 1."""
    rows = tokens[is_retraced(tokens)]
    return {uid: frozenset(o - 1 for o in orders) for uid, orders in rows.groupby("utterance_id").token_order}


def classify_gra(tokens, questions, post_hoc=True):
    """One row per mental verb (a TARGET_FORMS stem on the %mor tier, i.e. the dictionary form
    CHILDES lemmatizes the token to, tagged verb) in each parsed utterance of `tokens`
    (load_target_tokens): COLUMNS. `questions` is the set of question-typed utterance ids
    (is_question_type; %gra has no end mark). xxx/yyy/www tokens and retraced words (is_retraced) carry no
    %gra and are dropped; utterances with any other token missing a %gra annotation are skipped.
    post_hoc=False is the original (pre-2026-11-16) pipeline: an utterance with a retraced word is
    skipped too, losing 5.9% of mental-verb utterances, and classify_complement runs without its
    post hoc fixes."""
    tokens = tokens[~(tokens.gloss.isin(PLACEHOLDERS) & tokens.gra_index.isna())]
    if post_hoc:
        tokens = tokens[~is_retraced(tokens)]
    unparsed = tokens.loc[tokens.gra_index.isna() | tokens.gra_relation.isna(), "utterance_id"].unique()
    parsed = tokens[~tokens.utterance_id.isin(unparsed)].sort_values(["utterance_id", "gra_index"])
    ids = parsed.utterance_id.to_numpy()
    columns = [parsed.gra_index.astype(int).tolist(), parsed.gloss.tolist(), parsed.stem.tolist(),
               parsed.part_of_speech.tolist(), parsed.gra_relation.tolist(), parsed.gra_head.astype(int).tolist()]
    is_target = (parsed.stem.isin(TARGET_FORMS) & (parsed.part_of_speech == "verb")).to_numpy()
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    rows = []
    for start, end in zip(starts, np.r_[starts[1:], len(ids)]):
        targets = np.flatnonzero(is_target[start:end])
        if not len(targets):
            continue
        nodes = _gra_nodes(*(c[start:end] for c in columns))
        for k in targets + start:
            rows.append((ids[k], columns[2][k], columns[1][k], *_verb_row(nodes[columns[0][k]], ids[k] in questions, post_hoc)))
    return pd.DataFrame(rows, columns=COLUMNS)


def classify_gra_utterances(tokens, utterances, post_hoc=True):
    """classify_gra joined with utterance metadata (the gloss as `text`)."""
    questions = set(utterances.id[utterances.type.map(is_question_type)])
    return classify_gra(tokens, questions, post_hoc).merge(utterances.assign(text=utterances.gloss), on="id", how="left")


# spaCy parsing: the cross-check parser before CAIT, kept for notebooks/archive/childes_think_know_spacy.py


def target_verbs(doc):
    """TARGET_FORMS tokens tagged as verbs in a spaCy doc."""
    return [t for t in doc if t.lemma_ in TARGET_FORMS and t.pos_ == "VERB"]


def classify_docs(docs):
    """One row per mental verb in each spaCy doc: COLUMNS, with the doc's position in place of
    `id`. Also returns the count of target forms spaCy did not tag as verbs."""
    rows, non_verbs = [], collections.Counter()
    forms = {f for fs in TARGET_FORMS.values() for f in fs}
    for index, doc in enumerate(docs):
        for t in doc:
            if t.lower_ in forms and not (t.lemma_ in TARGET_FORMS and t.pos_ == "VERB"):
                non_verbs[(t.lower_, t.pos_)] += 1
        for verb in target_verbs(doc):
            rows.append((index, verb.lemma_, verb.lower_, *_verb_row(verb, doc[-1].text == "?", post_hoc=False)))
    return pd.DataFrame(rows, columns=["text_index", *COLUMNS[1:]]), non_verbs


def classify_texts(texts, nlp, batch_size=2000):
    """classify_docs over spaCy parses of `texts`."""
    return classify_docs(nlp.pipe(texts, batch_size=batch_size))


def target_utterances(utterances):
    """Utterances containing any TARGET_FORMS form as a whole word."""
    forms = "|".join(f for fs in TARGET_FORMS.values() for f in fs)
    return utterances[utterances.gloss.str.lower().str.contains(rf"(?<!\S)(?:{forms})(?!\S)", regex=True)]


def cait_extra_utterances(utterances, tokens):
    """Utterances CAIT should also parse that target_utterances misses: a TARGET_FORMS form with a
    clitic (think's, know'd), or a %mor TARGET_FORMS stem tagged verb under another spelling (fink,
    knowed, thinked). In utterance-id order, so cait_parse.py can append them after the others."""
    forms = "|".join(f for fs in TARGET_FORMS.values() for f in fs)
    clitic = utterances.gloss.str.lower().str.contains(rf"(?<!\S)(?:{forms})(?:n't|'s|'re|'ll|'ve|'d|'m)(?!\S)", regex=True)
    tagged = utterances.id.isin(tokens.utterance_id[tokens.stem.isin(list(TARGET_FORMS)) & (tokens.part_of_speech == "verb")])
    extra = utterances[(clitic | tagged) & ~utterances.id.isin(target_utterances(utterances).id)]
    return extra.sort_values("id")


def variant_targets(gra_verbs):
    """{(utterance id, CAIT word): lemma} for %gra verb tokens spelled other than TARGET_FORMS (fink,
    knowed, thinked, 'member), so classify_cait counts those words as the verb in those utterances
    only (in general 'sink' or 'leaned' are other verbs)."""
    forms = {f for fs in TARGET_FORMS.values() for f in fs}
    base = gra_verbs.form.str.lower().str.replace(r"(n't|'s|'re|'ll|'ve|'d|'m)$", "", regex=True)
    odd = gra_verbs[~base.isin(forms)].assign(base=base)
    return {(int(i), b): lemma for i, b, lemma in zip(odd.id, odd.base, odd.lemma)}


def parse_cached(texts, nlp, path, batch_size=2000, n_process=1):
    """spaCy docs for `texts`, parsed once and cached as a DocBin at `path`, so changes to
    classify_complement apply without reparsing. n_process > 1 needs an `if __name__ == "__main__"` guard."""
    from spacy.tokens import DocBin

    if not os.path.exists(path):
        docs = DocBin(attrs=["ORTH", "LEMMA", "POS", "TAG", "DEP", "HEAD"])
        for doc in nlp.pipe(texts, batch_size=batch_size, n_process=n_process):
            docs.add(doc)
        docs.to_disk(path)
    docs = list(DocBin().from_disk(path).get_docs(nlp.vocab))
    if len(docs) != len(texts) or any(d.text != t for d, t in zip(docs, texts)):
        raise ValueError(f"{path} was parsed from other texts (TARGET_FORMS changed?); delete it to reparse")
    return docs


def classify_utterances(utterances, nlp, path, n_process=1):
    """classify_docs over the target utterances (spaCy parses cached at `path`), joined with
    utterance metadata."""
    hits = target_utterances(utterances).reset_index(drop=True)
    texts = [parser_input(g, t) for g, t in zip(hits.gloss, hits.type)]
    verbs, _ = classify_docs(parse_cached(texts, nlp, path, n_process=n_process))
    return verbs.join(hits.assign(text=texts), on="text_index").drop(columns="text_index")


_CLITIC = re.compile(r"^(.+?)(n't|'s|'re|'ll|'ve|'d|'m)$")


def cait_words(gloss, drop=frozenset()):
    """[(CAIT word, 0-based position of the gloss word it comes from)] for a CHILDES gloss:
    xxx/yyy/www and the words at `drop` positions (retraced_positions, so CAIT sees the same words
    %gra parsed) left out, 'i' capitalized, clitics split off as UD does (what's -> what 's,
    don't -> do n't, can't -> ca n't; both pieces keep the gloss word's position)."""
    words = []
    for position, t in enumerate(gloss.split()):
        t = t.lower()
        if position in drop or t in PLACEHOLDERS:
            continue
        t = "I" + t[1:] if t == "i" or t.startswith("i'") else t
        m = _CLITIC.match(t)
        words += [(w, position) for w in (m.groups() if m else [t])]
    return words


def cait_input(gloss, utterance_type, drop=frozenset()):
    """CHILDES gloss -> CAIT (UD_English-CHILDES) words (cait_words), with a final ? for
    question-type utterances, . otherwise."""
    return [w for w, _ in cait_words(gloss, drop)] + ["?" if is_question_type(utterance_type) else "."]


def classify_cait(parses, utterances, post_hoc=True, variants=None):
    """One row per mental verb in CAIT parses (cait_parse.py: id, words, upos, heads, rels):
    COLUMNS, where a target is a TARGET_FORMS form tagged VERB, joined with utterance metadata.
    `variants` (variant_targets) adds other spellings, each in its own utterance. post_hoc as in
    classify_complement and is_matrix_polar (the retraced-word fix is in the parses themselves);
    a parse ending in ? is a question (cait_input)."""
    form_stem = {f: stem for stem, forms in TARGET_FORMS.items() for f in forms}
    variants = variants or {}
    rows = []
    for uid, words, upos, heads, rels in zip(parses.id, parses.words, parses.upos, parses.heads, parses.rels):
        lowered = [w.lower() for w in words]
        stems = [form_stem.get(w) or variants.get((uid, w)) for w in lowered]
        targets = [i for i, (st, p) in enumerate(zip(stems, upos)) if st and p == "VERB"]
        if not targets:
            continue
        indices = list(range(1, len(words) + 1))
        stems = [st or w for st, w in zip(stems, lowered)]
        nodes = _gra_nodes(indices, lowered, stems, upos, [r.split(":")[0] for r in rels], [int(h) for h in heads])
        rows += [(uid, stems[i], lowered[i], *_verb_row(nodes[i + 1], words[-1] == "?", post_hoc)) for i in targets]
    verbs = pd.DataFrame(rows, columns=COLUMNS)
    return verbs.merge(utterances.assign(text=utterances.gloss), on="id", how="left")


CLAUSAL = ("declarative", "interrogative")
QWEN_RUN = "out_v2"  # the second Qwen prompt (scripts/qwen_label.py, with the you know + wh-clause clarification)
# Qwen answers in the annotation scheme's names; these are the parsers' names for the same categories
QWEN_TO_PARSER = {"matrix_wh_question": "matrix_wh", "parenthetical": "left_clause"}


def load_qwen_labels(cache_dir, run=QWEN_RUN):
    """Qwen's category for each think/know token it labelled (cache/qwen/<run>/{disagreement,agreement,extra}.jsonl,
    scripts/qwen_label.py), indexed '<utterance id>:<lemma>:<k>' (k numbers a lemma's tokens in the
    utterance). The (matrix, embedded) answer becomes one category as for the v2 coders: the embedded
    label, unless the matrix is 'you know what' (discourse), parenthetical or a matrix wh-question;
    unclear if either is. Parser names (QWEN_TO_PARSER)."""
    frames = []
    # extra: disagreements that appeared after the main run (e.g. tokens CAIT first parsed later)
    for name in ("disagreement", "agreement", "extra"):
        path = os.path.join(cache_dir, "qwen", run, f"{name}.jsonl")
        if os.path.exists(path):
            frames.append(pd.read_json(path, lines=True))
    if not frames:
        return pd.Series(dtype=object)
    q = pd.concat(frames).drop_duplicates("item").fillna({"matrix": "unclear", "embedded": "unclear"})
    label = q.embedded.where(q.matrix != "you_know_what", "discourse")
    for matrix in ("parenthetical", "matrix_wh_question"):
        label = label.where(q.matrix != matrix, matrix)
    label = label.where((q.matrix != "unclear") & (q.embedded != "unclear"), "unclear")
    return pd.Series(label.replace(QWEN_TO_PARSER).values, index=q.item.values, name="category_qwen")


def majority_vote(gra, cait, qwen, fallback="cait"):
    """2-of-3 vote of %gra, CAIT and Qwen per token (aligned Series of categories; Qwen NaN where it
    has no label) on the clausal decision: declarative, interrogative or other. Where the parsers
    agree on that, Qwen isn't needed; otherwise the label two of the three give wins. With no majority,
    `fallback` decides: 'cait' (the default) takes CAIT's label; 'qwen' takes Qwen's where it has one
    (CAIT's where it doesn't). Returns (winning clausal decision, how it was decided: 'parsers agree',
    'majority', 'CAIT fallback' or 'Qwen fallback')."""
    clausal = lambda s: s.where(s.isin(CLAUSAL), "other")
    g, c, q = clausal(gra), clausal(cait), qwen.where(qwen.isna(), clausal(qwen.fillna("")))
    agree = g == c
    vote = g.where(agree, q.where((q == g) | (q == c)))
    to_qwen = vote.isna() & q.notna() if fallback == "qwen" else pd.Series(False, index=gra.index)
    how = pd.Series(np.where(agree, "parsers agree", np.where(vote.notna(), "majority", np.where(to_qwen, "Qwen fallback", "CAIT fallback"))), index=gra.index)
    return vote.fillna(q.where(to_qwen)).fillna(c), how


def majority_verbs(gra, cait, qwen, fallback="cait"):
    """think/know verb rows labelled by majority_vote. `gra` and `cait` are classify_gra_utterances /
    classify_cait rows, `qwen` load_qwen_labels. Tokens are %gra's think/know tokens, matched to CAIT's
    by utterance, lemma and k. Each row takes the whole parse row (category, detail, polar, subject,
    negated) of the parser that agrees with the vote, CAIT's when both do (CAIT's own category when the
    vote is 'other'); tokens CAIT didn't classify keep %gra's ('%gra only'). Adds k, category_gra,
    category_cait, category_qwen, vote (how it was decided) and parse ('gra' or 'cait', whose row it is).
    fallback='qwen' takes Qwen's category with no majority (parse 'qwen'; detail and the rest stay
    %gra's), as majority_vote describes."""
    k = lambda v: v[v.lemma.isin(["think", "know"])].assign(k=lambda d: d.groupby(["id", "lemma"]).cumcount())
    g, c = k(gra).reset_index(drop=True), k(cait)
    parse_cols = ["category", "detail", "polar", "subject", "negated"]
    out = g.merge(c[["id", "lemma", "k", *parse_cols]].rename(columns={col: f"{col}_cait" for col in parse_cols}), on=["id", "lemma", "k"], how="left")
    out = out.rename(columns={"category": "category_gra"})
    out["category_qwen"] = (out.id.astype(str) + ":" + out.lemma + ":" + out.k.astype(str)).map(qwen)
    matched = out.category_cait.notna()
    vote, how = majority_vote(out.category_gra, out.category_cait.fillna(out.category_gra), out.category_qwen, fallback)
    clausal = lambda s: s.where(s.isin(CLAUSAL), "other")
    use_qwen = matched & how.eq("Qwen fallback")
    use_cait = matched & ~use_qwen & (clausal(out.category_cait.fillna("")) == vote)
    out["vote"] = how.where(matched, "%gra only")
    out["parse"] = np.where(use_qwen, "qwen", np.where(use_cait, "cait", "gra"))
    out["category"] = out.category_qwen.where(use_qwen, out.category_cait.where(use_cait, out.category_gra))
    for col in parse_cols[1:]:
        out[col] = out[f"{col}_cait"].where(use_cait, out[col])
    return out.drop(columns=[f"{col}_cait" for col in parse_cols[1:]])


def read_conllu(path):
    """[(comments, words)] for each sentence of a CoNLL-U file: comments as {key: value}
    (`# key = value` lines), words as (index, form, lemma, upos, relation, head), lowercased,
    with the relation's subtype dropped (acl:relcl -> acl). Multiword-token and empty-node lines are skipped."""
    sentences, comments, words = [], {}, []
    with open(path) as f:
        for line in itertools.chain(f, [""]):
            line = line.rstrip("\n")
            if line.startswith("#"):
                key, _, value = line[2:].partition(" = ")
                comments[key] = value
            elif not line:
                if words:
                    sentences.append((comments, words))
                comments, words = {}, []
            elif not re.match(r"\d+[-.]", line):
                f_ = line.split("\t")
                words.append((int(f_[0]), f_[1].lower(), f_[2].lower(), f_[3], f_[7].split(":")[0], int(f_[6]) if f_[6] != "_" else 0))
    return sentences


def classify_conllu(sentences, reference=None, post_hoc=True):
    """One row per mental verb in each CoNLL-U sentence: sentence position, lemma, k (its
    occurrence among the sentence's verbs of that lemma), then COLUMNS[3:]. Verbs and lemmas come
    from `reference` (the gold sentences), so a parser's predicted trees of the same words are
    classified at the same verbs."""
    rows = []
    for n, ((_, words), (_, ref)) in enumerate(zip(sentences, reference or sentences)):
        nodes = _gra_nodes([w[0] for w in words], [w[1] for w in words], [r[2] for r in ref], [r[3] for r in ref], [w[4] for w in words], [w[5] for w in words])
        rows += [(n, r[2], *_verb_row(nodes[r[0]], ref[-1][1] == "?", post_hoc)) for r in ref if r[2] in TARGET_FORMS and r[3] == "VERB"]
    result = pd.DataFrame(rows, columns=["sentence", "lemma", *COLUMNS[3:]])
    return result.assign(k=result.groupby(["sentence", "lemma"]).cumcount())


def gold_utterance_ids(sentences, utterances):
    """sentence position -> childes-db utterance id for UD_English-CHILDES sentences whose corpus
    and CHILDES gloss (`childes_toks`) match an utterance's (the first, when several do)."""
    meta = pd.DataFrame([(n, c.get("corpus_name"), c.get("childes_toks", "").lower()) for n, (c, _) in enumerate(sentences)],
                        columns=["sentence", "corpus_name", "gloss"])
    keys = utterances[["id", "corpus_name"]].assign(gloss=utterances.gloss.str.lower()).drop_duplicates(["corpus_name", "gloss"])
    return meta.merge(keys, on=["corpus_name", "gloss"]).set_index("sentence").id


def gold_accuracy(gold, predicted, by="lemma"):
    """Accuracy of `predicted` categories (rows with `sentence`, `lemma`, `k`, `category`) against
    classify_conllu of the gold trees, overall and on verbs whose gold category is declarative or
    interrogative."""
    m = gold.merge(predicted[["sentence", "lemma", "k", "category"]], on=["sentence", "lemma", "k"], suffixes=("", "_pred"))
    clausal = m.category.isin(["declarative", "interrogative"])
    return pd.Series({
        "n": len(m), "accuracy": (m.category == m.category_pred).mean(),
        "n_clausal": clausal.sum(), "accuracy_clausal": (m.category == m.category_pred)[clausal].mean(),
    })


def with_context(rows, utterances, window=1):
    """`rows` (with an utterance `id`) plus its speaker_code and `context`: the utterance and up to
    `window` turns either side in its transcript, as 'CODE: gloss' joined by ' | ', with the
    row's own turn in [brackets]."""
    position = rows[["id"]].drop_duplicates().merge(utterances[["id", "transcript_id", "utterance_order", "speaker_code"]], on="id", how="left")
    offsets = np.arange(-window, window + 1)
    around = position.loc[position.index.repeat(len(offsets))].assign(offset=np.tile(offsets, len(position)))
    around["utterance_order"] += around.offset
    turns = around.merge(utterances[["transcript_id", "utterance_order", "speaker_code", "gloss"]], on=["transcript_id", "utterance_order"], suffixes=("_row", ""))
    turns["line"] = turns.speaker_code + ": " + turns.gloss
    turns.loc[turns.offset == 0, "line"] = "[" + turns.line + "]"
    context = turns.sort_values(["id", "offset"]).groupby("id").line.agg(" | ".join)
    return rows.assign(speaker_code=rows.id.map(position.set_index("id").speaker_code), context=rows.id.map(context))


def category_table(verbs, by=()):
    """Counts and within-group proportions of each complement category per lemma (and `by` columns)."""
    keys = ["lemma", *by]
    counts = verbs.groupby([*keys, "category"]).size().unstack("category", fill_value=0)
    counts = counts.reindex(columns=[c for c in CATEGORIES if c in counts.columns])
    counts["total"] = counts.sum(axis=1)
    counts["p_decl_of_clausal"] = counts.declarative / (counts.declarative + counts.interrogative)
    counts["p_interrog_of_clausal"] = counts.interrogative / (counts.declarative + counts.interrogative)
    counts["p_other"] = 1 - (counts.declarative + counts.interrogative) / counts.total
    counts["p_none"] = counts.none / counts.total
    return counts


def polar_table(verbs):
    """Per lemma, for declarative and interrogative complements: count and the share whose
    matrix clause is a polar question (is_matrix_polar: do you know where it is?)."""
    clausal = verbs[verbs.category.isin(["declarative", "interrogative"])]
    table = clausal.groupby(["lemma", "category"]).polar.agg(n="size", polar="sum", p_polar="mean").unstack("category")
    return table.swaplevel(axis=1).sort_index(axis=1)


def bootstrap_p_interrog(verbs, n_boot=2000, seed=0):
    """Per lemma: P(interrogative | declarative or interrogative) with a 95% CI from
    resampling transcripts (utterances within a transcript are not independent)."""
    rng = np.random.default_rng(seed)
    rows = []
    for lemma, group in verbs[verbs.category.isin(["declarative", "interrogative"])].groupby("lemma"):
        per = group.groupby("transcript_id").category.agg(
            interrog=lambda c: (c == "interrogative").sum(), n="size"
        )
        draws = rng.integers(0, len(per), size=(n_boot, len(per)))
        boot = per.interrog.to_numpy()[draws].sum(1) / per.n.to_numpy()[draws].sum(1)
        rows.append((lemma, per.interrog.sum() / per.n.sum(), *np.quantile(boot, [0.025, 0.975]), len(per)))
    return pd.DataFrame(rows, columns=["lemma", "p_interrog", "ci_low", "ci_high", "n_transcripts"]).set_index("lemma")


def ablation_sweep(table, fractions):
    """Remove (ablation) or relabel as think (counterfactual 1) a fraction f of know+interrogative
    uses. `table` is category_table(verbs) indexed by lemma. Rows per f: know's and think's
    resulting declarative-per-interrogative ratio (inf for know at f = 1), and the share of all
    know uses removed."""
    know, think = table.loc["know"], table.loc["think"]
    moved = pd.Series(fractions) * know.interrogative
    return pd.DataFrame({
        "fraction": fractions,
        "know_interrog_left": know.interrogative - moved,
        "know_decl_per_interrog": know.declarative / (know.interrogative - moved),
        "share_of_know_removed": moved / know.total,
        "think_decl_per_interrog_cf1": think.declarative / (think.interrogative + moved),
    })


def augmentation_sweep(table, multiples):
    """Add m * (know's interrogative count) think+interrogative uses, know unchanged (counterfactual 2).
    Rows per m: think's resulting declarative-per-interrogative ratio and the share of all think
    uses that are added."""
    know, think = table.loc["know"], table.loc["think"]
    added = pd.Series(multiples) * know.interrogative
    return pd.DataFrame({
        "multiple": multiples,
        "think_interrog_added": added,
        "think_decl_per_interrog": think.declarative / (think.interrogative + added),
        "share_of_think_added": added / (think.total + added),
    })


def ablation_options(table):
    """The planned manipulations of think's and know's clausal complements, one row each, from
    `table` (category_table indexed by lemma; D, I, N = declarative, interrogative, total):
    1. remove know + interrogative uses until know's I = D, and as many think + declarative uses
       (so the two verbs lose the same number of uses);
    2. relabel think + declarative uses as interrogative until think's I / (D + I) is know's;
    3. relabel know + interrogative uses as declarative until know's I / (D + I) is think's.
    Columns: uses changed (rounded up), as a share of the changed category and of the verb's uses,
    and each verb's resulting I / (D + I), D / N, I / N and N."""
    k, t = table.loc["know"], table.loc["think"]
    share = lambda v: v.interrogative / (v.declarative + v.interrogative)
    n1 = np.ceil(k.interrogative - k.declarative)
    n2 = np.ceil(share(k) * (t.declarative + t.interrogative) - t.interrogative)
    n3 = np.ceil(k.interrogative - share(t) * (k.declarative + k.interrogative))
    # (know D, I, N), (think D, I, N), uses changed, changed category's count
    states = {
        "observed": ((k.declarative, k.interrogative, k.total), (t.declarative, t.interrogative, t.total), 0, np.nan),
        "1: remove know interrog. + think decl.": ((k.declarative, k.interrogative - n1, k.total - n1), (t.declarative - n1, t.interrogative, t.total - n1), n1, k.interrogative),
        "2: think decl. -> interrog.": ((k.declarative, k.interrogative, k.total), (t.declarative - n2, t.interrogative + n2, t.total), n2, t.declarative),
        "3: know interrog. -> decl.": ((k.declarative + n3, k.interrogative - n3, k.total), (t.declarative, t.interrogative, t.total), n3, k.interrogative),
    }
    rows = {}
    for name, ((kd, ki, kn), (td, ti, tn), n, source) in states.items():
        verb_total = k.total if name.startswith(("1", "3")) else t.total
        rows[name] = {
            "uses_changed": n, "share_of_category": n / source, "share_of_verb_uses": n / verb_total,
            "know_p_interrog": ki / (kd + ki), "think_p_interrog": ti / (td + ti),
            "know_decl_share": kd / kn, "know_interrog_share": ki / kn, "think_decl_share": td / tn, "think_interrog_share": ti / tn,
            "know_total": kn, "think_total": tn,
        }
    return pd.DataFrame(rows).T


def equalizing_removal(table, targets):
    """For each target interrogative share p of clausal complements (between think's and know's),
    the removals that give both verbs p: know + interrogative uses removed, I_k - D_k p / (1 - p),
    and think + declarative uses removed, D_t - I_t (1 - p) / p, with each as a share of that verb's uses."""
    k, t = table.loc["know"], table.loc["think"]
    p = pd.Series(targets)
    know_removed = k.interrogative - k.declarative * p / (1 - p)
    think_removed = t.declarative - t.interrogative * (1 - p) / p
    return pd.DataFrame({
        "target_p_interrog": p, "know_interrog_removed": know_removed, "think_decl_removed": think_removed,
        "total_removed": know_removed + think_removed,
        "share_of_know_removed": know_removed / k.total, "share_of_think_removed": think_removed / t.total,
    })


def removal_crossings(table):
    """Where removing know + interrogative and think + declarative uses at the same time first gives
    both verbs the same interrogative share, for two schedules (`table` as in ablation_options):
    the same number n from each, the smaller root of n^2 - n (I_k + D_t) + I_k D_t - I_t D_k = 0;
    and the same fraction f of each category, 1 - f = sqrt(I_t D_k / (I_k D_t)). One row per
    schedule: uses removed from each verb, as a share of its category and of its uses, and the
    common share reached."""
    k, t = table.loc["know"], table.loc["think"]
    b = k.interrogative + t.declarative
    n = (b - np.sqrt(b * b - 4 * (k.interrogative * t.declarative - t.interrogative * k.declarative))) / 2
    f = 1 - np.sqrt(t.interrogative * k.declarative / (k.interrogative * t.declarative))
    rows = {}
    for name, know_removed, think_removed in (("same number", n, n), ("same fraction", f * k.interrogative, f * t.declarative)):
        rows[name] = {
            "know_interrog_removed": know_removed, "think_decl_removed": think_removed,
            "share_of_know_interrog": know_removed / k.interrogative, "share_of_think_decl": think_removed / t.declarative,
            "share_of_know_uses": know_removed / k.total, "share_of_think_uses": think_removed / t.total,
            "p_interrog": (k.interrogative - know_removed) / (k.declarative + k.interrogative - know_removed),
        }
    return pd.DataFrame(rows).T


def parallel_relabelling(table, targets):
    """Relabel think + declarative uses as interrogative and know + interrogative uses as
    declarative at the same time, so both verbs reach a common interrogative share p of their
    clausal complements (between think's and know's; `table` as in ablation_options). Rows per p:
    think uses relabelled, p (D_t + I_t) - I_t; know uses relabelled, I_k - p (D_k + I_k); their
    total; and each as a share of the relabelled category."""
    k, t = table.loc["know"], table.loc["think"]
    p = pd.Series(targets, dtype=float)
    think_n = p * (t.declarative + t.interrogative) - t.interrogative
    know_n = k.interrogative - p * (k.declarative + k.interrogative)
    return pd.DataFrame({
        "target_p_interrog": p, "think_decl_relabelled": think_n, "know_interrog_relabelled": know_n, "total_relabelled": think_n + know_n,
        "share_of_think_decl": think_n / t.declarative, "share_of_know_interrog": know_n / k.interrogative,
    })


def parallel_relabelling_even(table):
    """The common share p at which parallel_relabelling relabels the same number of uses of each
    verb: p = (I_k + I_t) / (D_k + I_k + D_t + I_t)."""
    k, t = table.loc["know"], table.loc["think"]
    return (k.interrogative + t.interrogative) / (k.declarative + k.interrogative + t.declarative + t.interrogative)


def augmentation_crossing(table):
    """The m at which augmented think's declarative-per-interrogative ratio falls to know's observed one:
    D_t / (I_t + m I_k) = D_k / I_k, so m = (D_t I_k / D_k - I_t) / I_k."""
    know, think = table.loc["know"], table.loc["think"]
    return (think.declarative * know.interrogative / know.declarative - think.interrogative) / know.interrogative
