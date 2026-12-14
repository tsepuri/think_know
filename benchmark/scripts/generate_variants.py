"""Expand sentences.csv into sentences_with_variants.csv, used by create_pairs.py.

Two independent expansion passes, per condition in config.json:

1. Structural expansion (utils.py conjugation tables): for each dimension in
   a condition's `manipulated_types` that isn't already one of its
   `comparison_types` (those already exist as separate authored rows), add
   sibling rows - tense (present->past), matrix_subj_category (the other
   persons), matrix_type (declarative->polar_question), negation, and
   complementizer (that-deletion). Every helper returns None when the
   expected literal text isn't found (e.g. a matrix verb already in bare
   do-support form), and the row is just left as-is rather than guessed at.

2. Lexical variation (vocabulary.csv): applied once per assertion-forming set
   (the same 4/6-sentence unit comparison_grouping pairs in create_pairs.py),
   not per row and not per whole group_id, so a "differences" assertion's
   sentences stay about the same rumor/weather/mishap instance while
   different tense/person/etc. combinations within one group_id still get
   independently varied. On top of the unchanged base copy, up to
   --n-variants (2 by default) more full copies are generated per set - fewer
   when a set can't be varied into that many distinct copies, since a copy
   identical to the base or to another variant is dropped. In a condition with
   free_embedded_clause, a copy first gets a different embedded clause
   (with probability embedded_clause_swap_prob); then a random
   min_slots_modified..max_slots_modified substitutions are stacked, drawn from
   whichever vocabulary slots actually match text present in that set's rows
   (now including the swapped-in clause). Both are set in variant_config.json,
   for every condition or overridden per condition code.

   The control_verb slot (start, investigate) swaps a control row's matrix verb,
   reinflecting each of its forms and updating matrix_verb. Right after
   structural expansion, fit_control_verbs picks each control row's verb by
   the `requires` of the verbs and nouns (a past copy of 'John investigates the
   rumor' becomes 'John started the rumor', but 'John investigated the secret'). The modal slot
   (might, may) puts a modal before the matrix verb of every row in the set
   ('John thinks so.' -> 'John might think so.'), where its `requires` allow.

   A condition with few structural manipulations has few sets to vary, so
   variant_config.json's min_sets keeps adding variants, round-robin over a
   condition's sets (across all its seeds), past --n-variants until the
   condition has that many sets in total (base copies included) or none of its
   sets can be varied further. No sentence is written twice (see
   build_variants), and no variant names one person twice in a sentence.

   A group_id holds one condition's seeds (seed_id): authored sets with the
   same labels and different content, each expanded independently.

   A condition's config.json `exclusions` (each a `match` on column values
   plus the `reason`) drop every set with a matching row - base copies before
   variation, variants as they're drawn (see matching_exclusion). Its
   `row_exclusions` drop just the matching rows, before variation.

   A vocabulary entry's `requires` (<column>:<value>[,<value>..], see
   parse_requires) restricts where it may be swapped in; a substitution is
   never allowed to newly break one, whichever word it's on.
"""
import argparse
import collections
import json
import random
import re
import sys

import pandas as pd

import utils

PERSONS = ["first_person", "second_person", "third_person"]
# sentences.csv column values only structural expansion produces, which a `requires` may still name
GENERATED_VALUES = {"tense": {"past"}, "negation": {"yes"}, "matrix_type": {"polar_question"}, "matrix_subj_category": set(PERSONS)}
# slots whose words are swapped for one another wherever they appear. person has its own
# rename/pronoun handling, and embedded_clause/complementizer/determiner their own logic
SIMPLE_SLOTS = ["weather_predicate", "content_noun", "judgment", "object", "hiding_verb", "mishap_object", "mishap_verb"]
# the "content" a free_embedded_clause condition swaps first, before any of the above: a clause
# ("John knows where Mary hid the keys") or, in a mini-discourse, its wh-question ("A: Where are my keys?")
CLAUSE_SLOTS = ["embedded_clause", "wh_question", "polar_question"]
# matrix verbs of control rows, swapped with reinflection (utils.VERB_FORMS) rather than as plain words
CONTROL_VERB_SLOT = "control_verb"
# modals put before the matrix verb of a whole set, which goes bare (utils.add_modal)
MODAL_SLOT = "modal"

def load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_sentences(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df


def load_vocabulary(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df


def condition_for_row(conditions, row):
    for c in conditions:
        if c["phenomenon"] == row["phenomenon"] and (c.get("subtype") or "") == (row["subtype"] or ""):
            return c
    return None


# ---------------------------------------------------------------------------
# Structural expansion
# ---------------------------------------------------------------------------

# (group_id, dimension, matrix_type) -> times a manipulation the config asks for couldn't be applied
SKIPPED = collections.Counter()


def _skip(row, dimension):
    SKIPPED[(row["group_id"], dimension, row["matrix_type"])] += 1


def _wants(dimension, manipulated_types, comparison_types):
    return dimension in manipulated_types and dimension not in comparison_types

# TODO: abstract expand method to get rid of duplicate code
def expand_person(row, manipulated_types, comparison_types):
    if not _wants("matrix_subj_category", manipulated_types, comparison_types):
        return [row]
    rows = [row]
    base_person = row["matrix_subj_category"]
    for person in PERSONS:
        if person == base_person or base_person not in PERSONS:
            continue
        result = utils.change_person(row["sentence"], row["matrix_subj"], row["matrix_verb"], base_person, person, row["tense"], row["matrix_type"], row["negation"])
        if result is None:
            _skip(row, "matrix_subj_category")
            continue
        new_sentence, new_subj = result
        rows.append({**row, "sentence": new_sentence, "matrix_subj_category": person, "matrix_subj": new_subj})
    return rows


def expand_matrix_type(row, manipulated_types, comparison_types):
    if not _wants("matrix_type", manipulated_types, comparison_types) or row["matrix_type"] != "declarative":
        return [row]
    new_sentence = utils.make_polar_question(row["sentence"], row["matrix_subj"], row["matrix_verb"], row["matrix_subj_category"], row["tense"])
    if new_sentence is None:
        _skip(row, "matrix_type")
        return [row]
    return [row, {**row, "sentence": new_sentence, "matrix_type": "polar_question"}]


def expand_tense(row, manipulated_types, comparison_types):
    if not _wants("tense", manipulated_types, comparison_types) or row["tense"] != "present":
        return [row]
    new_sentence = utils.change_tense(row["sentence"], row["matrix_subj"], row["matrix_verb"], row["matrix_subj_category"], "present", "past", row["matrix_type"], row["negation"])
    if new_sentence is None:
        _skip(row, "tense")
        return [row]
    return [row, {**row, "sentence": new_sentence, "tense": "past"}]


def expand_negation(row, manipulated_types, comparison_types):
    if not _wants("negation", manipulated_types, comparison_types) or row["negation"] != "no":
        return [row]
    new_sentence = utils.negate_clause(row["sentence"], row["matrix_subj"], row["matrix_verb"], row["matrix_subj_category"], row["tense"], row["matrix_type"])
    if new_sentence is None:
        _skip(row, "negation")
        return [row]
    # a negative answer takes "No," ('No, I don't think so.', not 'Yes, I don't think so.')
    new_sentence = re.sub(r"^Yes,", "No,", new_sentence)
    return [row, {**row, "sentence": new_sentence, "negation": "yes"}]


def expand_structural(row, manipulated_types, comparison_types):
    """Tense/person/matrix_type/negation each add a sibling row within the
    same assertion set - every comparison_type value gets the same treatment,
    so pairing stays intact. Complementizer and preposition are deliberately
    not included here for now since they only vary one side of its paired
    comparison_type (complementizer: only the declarative side, never
    'whether'; preposition: only the PP side, never NP's constant 'NA'), so
    neither can be a per-row sibling without orphaning the never-varying side
    into its own group - see duplicate_for_axis, which instead duplicates the set."""
    rows = [row]
    for step in (expand_person, expand_matrix_type, expand_tense, expand_negation):
        next_rows = []
        for r in rows:
            next_rows.extend(step(r, manipulated_types, comparison_types))
        rows = next_rows
    return rows


def _toggle_complementizer_row(r):
    new_sentence = utils.toggle_complementizer(r["sentence"], r["complementizer"])
    return None if new_sentence is None else (new_sentence, {"complementizer": "none"})


def _toggle_preposition_row(r):
    result = utils.toggle_preposition(r["sentence"], r["matrix_verb"], r["matrix_subj_category"], r["tense"], r["preposition"])
    return None if result is None else (result[0], {"preposition": result[1]})


# (dimension, unmodified-state tag, toggled-state tag, per-row toggle fn) - tags are the
# literal value that column takes (matches "complementizer"/"preposition" column values),
# so they're meaningful on their own in unique_id, not arbitrary labels like "orig".
AXES = [
    ("complementizer", "that", "none", _toggle_complementizer_row),
    ("preposition", "about", "of", _toggle_preposition_row),
]


def duplicate_for_axis(rows, dimension, unmodified_tag, toggled_tag, manipulated_types, comparison_types, toggle_row):
    """Yield (tag, rows) pairs for one axis. If `dimension` isn't a wanted
    manipulated_type, yields a single (None, rows) - axis not applicable,
    no tag needed. Otherwise yields (unmodified_tag, rows) - the unchanged
    set - and, if any row actually changes, (toggled_tag, rows) - a second
    full copy with `toggle_row` applied wherever it succeeds (rows where it
    doesn't - e.g. the comparison_type side that never varies along this
    axis - pass through unchanged, so they end up correctly present in
    *both* copies instead of orphaned into their own group)."""
    if not _wants(dimension, manipulated_types, comparison_types):
        yield None, rows
        return
    yield unmodified_tag, rows
    toggled = []
    changed = False
    for r in rows:
        result = toggle_row(r)
        if result is None:
            toggled.append(r)
        else:
            new_sentence, updates = result
            toggled.append({**r, "sentence": new_sentence, **updates})
            changed = True
    if changed:
        yield toggled_tag, toggled


def duplicate_for_axes(structural_rows, manipulated_types, comparison_types):
    """Chain duplicate_for_axis over every axis (complementizer, preposition),
    yielding (axis_tags, rows) - axis_tags is a tuple of the tags that apply
    to this copy (empty if neither axis is manipulated for this condition)."""
    copies = [((), structural_rows)]
    for dimension, unmod_tag, tog_tag, toggle_row in AXES:
        next_copies = []
        for existing_tags, rows in copies:
            for axis_tag, axis_rows in duplicate_for_axis(rows, dimension, unmod_tag, tog_tag, manipulated_types, comparison_types, toggle_row):
                new_tags = existing_tags if axis_tag is None else existing_tags + (axis_tag,)
                next_copies.append((new_tags, axis_rows))
        copies = next_copies
    return copies


# ---------------------------------------------------------------------------
# Vocabulary + `requires`
# ---------------------------------------------------------------------------

DETERMINER_SLOT = "determiner" 
NOUN_SLOTS = ("content_noun", "object", "mishap_object")
NON_WH_COMPLEMENTIZERS = {"that", "whether"}
NON_FEATURE_COLUMNS = {"word", "slot", "requires", "notes", "childes_count", "childes_lemma_count"}


def parse_requires(text):
    """vocabulary.csv `requires` -> {column: {values}}. Syntax is
    <column>:<value>[,<value>...], with ';' between several requirements
    (all must hold). <column> is either a sentences.csv column - the row
    being varied must have one of the values, e.g. matrix_verb:think,know,
    paradigm:mini-discourse, complementizer:where,why - or a vocabulary.csv
    feature column - some word in the sentence must have one of the values,
    e.g. breakable:1 on a mishap_verb wants a breakable object present."""
    reqs = {}
    for part in (text or "").split(";"):
        part = part.strip()
        if not part:
            continue
        column, sep, values = part.partition(":")
        values = {v.strip() for v in values.split(",") if v.strip()}
        if not sep or not column.strip() or not values:
            raise ValueError(f"bad requires {text!r}: expected <column>:<value>[,<value>...]")
        reqs[column.strip()] = values
    return reqs


class Vocabulary:
    """vocabulary.csv plus the lookups `requires` checking needs. Raises on a
    malformed `requires` or one naming a column that's in neither
    sentences.csv nor vocabulary.csv; a value that never occurs in that
    sentences.csv column (or in the vocabulary slot of the same name, for
    e.g. complementizer) is only recorded in `warnings`, since it may just
    be a value no base sentence uses yet."""

    def __init__(self, vocab_df, sentences_df):
        self.records = vocab_df.to_dict("records")
        self.sentence_columns = set(sentences_df.columns)
        self.feature_columns = set(vocab_df.columns) - NON_FEATURE_COLUMNS
        self.warnings = []
        self._pools = {}
        for entry in self.records:
            self._pools.setdefault(entry["slot"], []).append(entry)
        self.wh_complementizers = {e["word"] for e in self.pool("complementizer")} - NON_WH_COMPLEMENTIZERS
        for slot in SIMPLE_SLOTS + CLAUSE_SLOTS + [DETERMINER_SLOT, CONTROL_VERB_SLOT, MODAL_SLOT, "person", "pronoun", "complementizer"]:
            if not self.pool(slot):
                self.warnings.append(f"vocabulary.csv has no {slot!r} entries (a renamed slot?) - that slot won't be varied")
        for entry in self.pool(DETERMINER_SLOT):
            if entry["number"] not in ("sg", "pl", ""):
                self.warnings.append(f"determiner {entry['word']!r}: number {entry['number']!r} should be sg, pl, or blank for either")
        self.constrained = []  # (entry, parsed requires) for entries that have one
        for entry in self.records:
            try:
                reqs = parse_requires(entry["requires"])
            except ValueError as err:
                raise ValueError(f"vocabulary.csv, {entry['word']!r}: {err}") from None
            for column, values in reqs.items():
                self._check_requirement(entry, column, values, sentences_df)
            if reqs:
                self.constrained.append((entry, reqs))
        # a clause that lists no complementizers is for that/whether/none only
        # - a wh-word needs a clause that names it (see requires_violations)
        self.unlicensed_clauses = [e for e in self.pool("embedded_clause") if "complementizer" not in parse_requires(e["requires"])]
        self._words_in_cache = {}

    def _check_requirement(self, entry, column, values, sentences_df):
        if column in self.sentence_columns:
            known = set(sentences_df[column]) | {e["word"] for e in self.pool(column)} | GENERATED_VALUES.get(column, set())
            for value in sorted(values - known):
                self.warnings.append(f"{entry['word']!r} requires {column}:{value}, but no {column} in sentences.csv or vocabulary.csv is {value!r}")
        elif column not in self.feature_columns:
            raise ValueError(f"vocabulary.csv, {entry['word']!r}: requires column {column!r} is in neither sentences.csv nor vocabulary.csv")

    def pool(self, slot):
        return self._pools.get(slot, [])

    def noun(self, word):
        for slot in NOUN_SLOTS:
            for entry in self.pool(slot):
                if entry["word"].lower() == word.lower():
                    return entry
        return None

    def words_in(self, text):
        """Vocabulary entries whose word appears in `text`."""
        if text not in self._words_in_cache:
            self._words_in_cache[text] = [e for e in self.records if "<" not in e["word"] and _contains(text, e["word"])]
        return self._words_in_cache[text]


def _row_value(row, column, vocab):
    """row[column], except a wh_question's complementizer is the wh-word it
    fronts: 'Where does John know Mary hid the keys?' is 'none' in
    sentences.csv, but for `requires` purposes (and for varying it in step with
    its embedded-wh siblings) it's 'where'."""
    value = row[column]
    if column == "complementizer" and value not in vocab.wh_complementizers and row["matrix_type"] == "wh_question":
        first = re.match(r"\w+", row["sentence"])
        if first and first.group(0).lower() in vocab.wh_complementizers:
            return first.group(0).lower()
    return value


def requirement_met(column, values, row, text, vocab, context=None):
    """One parsed `requires` entry. A sentences.csv column is checked against
    the row; a vocabulary feature column against the vocabulary words present
    in `text` (or in `context`, when the requirement is about one specific
    word - a determiner's noun - rather than anything in the sentence)."""
    if column in vocab.sentence_columns:
        return _row_value(row, column, vocab) in values
    words = context if context is not None else vocab.words_in(text)
    return any(e.get(column) in values for e in words)


def requires_violations(rows, vocab):
    """(row index, slot, column) for every unmet `requires` among the
    vocabulary words present in `rows`. A substitution is safe when it leaves
    this no bigger than before - which grandfathers the unmet requirements
    that are the point of a control row (e.g. 'about' with 'John starts
    about the rumor') while catching a swap that newly breaks one: 'message'
    into a partition that has start rows, or 'vase' -> 'coffee' under 'broke'.
    Determiners are left out - their requirement is about their own noun, see
    find_determiner_candidates.

    Also counted: a wh-complementizer on a clause that doesn't list any
    ('Where did John know the message was true?') - only clauses whose
    `requires` names complementizers (e.g. 'Mary hid the keys') license one."""
    found = set()
    for i, row in enumerate(rows):
        present = None
        for entry, reqs in vocab.constrained:
            if entry["slot"] == DETERMINER_SLOT:
                continue
            if entry["slot"] == "embedded_clause":
                present = present if present is not None else _present_tensed(row)
                text = present
            else:
                text = row["sentence"]
            # a control verb is inflected (starts, started), so it's found by matrix_verb, not its text
            present_here = row["matrix_verb"] == entry["word"] if entry["slot"] == CONTROL_VERB_SLOT else _contains(text, entry["word"])
            if not present_here:
                continue
            for column, values in reqs.items():
                if not requirement_met(column, values, row, text, vocab):
                    found.add((i, entry["slot"], column))
        if _row_value(row, "complementizer", vocab) in vocab.wh_complementizers:
            present = present if present is not None else _present_tensed(row)
            if any(_contains(present, e["word"]) for e in vocab.unlicensed_clauses):
                found.add((i, "embedded_clause", "complementizer"))
    return found


# ---------------------------------------------------------------------------
# Follow-up agreement (config.json "followup_agreement")
# ---------------------------------------------------------------------------

# present -> past for every copula / do-support form outside the matrix verb
PAST_FORMS = {"is": "was", "are": "were", "isn't": "wasn't", "aren't": "weren't", "doesn't": "didn't", "don't": "didn't"}
# B's reply about A's matrix subject: 'A: John knows that X. B: No, he doesn't.'
_SUBJECT_REPLY = re.compile(r"\bB: (No|Yes), (\w+) (do|does|did)(n't)?\b")
_TURN_START = re.compile(r"\b([AB]: )([a-z])")
REPLY_PRONOUN = {"first_person": "you", "second_person": "I"}
GENDER_PRONOUN = {"M": "he", "F": "she"}


def reply_pronoun(row, vocab):
    """The pronoun B uses for A's matrix subject: I -> you, you -> I, a name or role
    noun -> he/she by its vocabulary.csv gender (they when it's 'any' or unknown), a
    pronoun subject -> itself."""
    person = row["matrix_subj_category"]
    if person in REPLY_PRONOUN:
        return REPLY_PRONOUN[person]
    subj = row["matrix_subj"]
    if subj.lower() in ("he", "she", "they"):
        return subj.lower()
    entry = next((e for e in vocab.pool("person") if e["word"].lower() == subj.lower()), None)
    return GENDER_PRONOUN.get(entry["gender"] if entry else "", "they")


def agree_followup(row, vocab):
    """Keep a sentence's follow-up (a second clause, sentence or discourse turn that
    structural expansion and lexical swaps don't know about) in agreement with its
    matrix clause, for conditions with "followup_agreement": true:
    - tense: in a past row every present copula/do-support form goes past ('John
      thought it was raining, and it is not raining.' -> '.., and it was not raining.'),
      since change_tense only moves the matrix verb and the first copula;
    - B's reply about A's subject follows A's person, gender and tense ('A: I know
      that X. B: No, you don't.', 'A: Mary knows .. B: No, she doesn't.');
    - a turn label is followed by a capital ('A: you know' -> 'A: You know').
    The follow-up's own pronoun for the embedded subject ('No, it isn't.', 'It is
    not open.') is authored per seed, so seeds keep embedded subjects that no
    person swap can reach (it, they, the store), never a name."""
    sentence = row["sentence"]
    if row["tense"] == "past":
        sentence = re.sub(r"\b(" + "|".join(re.escape(f) for f in PAST_FORMS) + r")(?![\w'])",
                          lambda m: PAST_FORMS[m.group(1)], sentence)

    def reply(m):
        pronoun = reply_pronoun(row, vocab)
        person = "third_person" if pronoun in ("he", "she") else "other"
        return f"B: {m.group(1)}, {pronoun} {utils.do_form(person, row['tense'])}{m.group(4) or ''}"

    sentence = _SUBJECT_REPLY.sub(reply, sentence)
    sentence = _TURN_START.sub(lambda m: m.group(1) + m.group(2).upper(), sentence)
    return {**row, "sentence": sentence}


# ---------------------------------------------------------------------------
# Lexical variation
# ---------------------------------------------------------------------------

# sentence-initial, or right after a discourse turn label ("A: Where are my keys?")
_SENTENCE_START = re.compile(r"(?:^|[.?!:]\s+)$")

DEFAULT_VARIATION = {
    "embedded_clause_swap_prob": 0.5,  # chance a variant first gets a different embedded clause
    "min_slots_modified": 1,           # then this many..
    "max_slots_modified": 2,           # ..to this many other slots modified
    "min_sets": 0,                     # keep adding variants until a condition has this many sets
}


def variation_settings(variant_config, condition):
    """DEFAULT_VARIATION, overridden by variant_config.json's top-level
    settings, overridden in turn by its "conditions" entry for this
    condition's code (e.g. {"conditions": {"cpq": {"max_slots_modified": 3}}})."""
    top_level = {k: v for k, v in variant_config.items() if k != "conditions"}
    per_condition = variant_config.get("conditions", {}).get(condition.get("code"), {})
    settings = {**DEFAULT_VARIATION, **top_level, **per_condition}
    unknown = settings.keys() - DEFAULT_VARIATION.keys()
    if unknown:
        raise ValueError(f"variant_config.json: unknown setting(s) {sorted(unknown)}")
    if settings["min_sets"] < 0:
        raise ValueError(f"variant_config.json needs min_sets >= 0, got {settings['min_sets']}")
    if not 0 <= settings["min_slots_modified"] <= settings["max_slots_modified"]:
        raise ValueError(f"variant_config.json needs 0 <= min_slots_modified <= max_slots_modified, got {settings}")
    return settings


def _contains(sentence, word):
    return re.search(r"\b" + re.escape(word) + r"\b", sentence, re.IGNORECASE) is not None


def _replace_all(sentence, old, new):
    """Whole-word, case-insensitive replace; `new` is capitalized when it
    lands at the start of a sentence or discourse turn ('Where are my keys?'
    -> 'When did Mary eat the cookies?')."""
    def sub(match):
        at_start = _SENTENCE_START.search(sentence[:match.start()]) is not None
        return new[:1].upper() + new[1:] if at_start else new
    return re.sub(r"\b" + re.escape(old) + r"\b", sub, sentence, flags=re.IGNORECASE)


def _substitutable(rows, old, alternatives, vocab):
    """The `alternatives` to `old` that don't leave any `requires` newly unmet."""
    before = requires_violations(rows, vocab)
    return [a for a in alternatives if requires_violations(_apply_simple(rows, old, a), vocab) <= before]


def find_simple_candidates(rows, pool, vocab):
    """Words from `pool` that appear in at least one row's sentence, each
    mapped to alternatives from the same pool (all members, minus itself,
    and minus any that would newly break a `requires`)."""
    found = {}
    for entry in pool:
        word = entry["word"]
        if not any(_contains(r["sentence"], word) for r in rows):
            continue
        alternatives = _substitutable(rows, word, [e["word"] for e in pool if e["word"] != word], vocab)
        if alternatives:
            found[word] = alternatives
    return found


def find_control_verb_candidate(rows, vocab):
    """(old, alternatives) for the control_verb-slot matrix verb of this set's control
    rows, or None. Alternatives that would newly break a `requires` are dropped."""
    pool = [e["word"] for e in vocab.pool(CONTROL_VERB_SLOT)]
    present = {r["matrix_verb"] for r in rows if r["condition"] == "control" and r["matrix_verb"] in pool}
    if len(present) != 1:
        return None
    (old,) = present
    before = requires_violations(rows, vocab)
    alternatives = [a for a in pool if a != old and requires_violations(_apply_control_verb(rows, old, a), vocab) <= before]
    return (old, alternatives) if alternatives else None


def fit_control_verbs(rows, vocab):
    """Give each control row the first control_verb-slot verb, in vocabulary.csv
    order (start, investigate, like), that leaves its row with the fewest unmet
    `requires` - its own (start needs tense:past, since 'John starts the rumor'
    is odd as a simple present; investigate an investigable noun) and the
    nouns' (secret can't be started). So 'John started the rumor', 'John
    investigated the secret', 'John investigates the rumor', 'John likes the
    song'. Ties keep the earlier verb; rows whose verb is outside the slot stay."""
    pool = [e["word"] for e in vocab.pool(CONTROL_VERB_SLOT)]
    out = []
    for r in rows:
        if r["condition"] != "control" or r["matrix_verb"] not in pool:
            out.append(r)
            continue
        options = [_apply_control_verb([r], r["matrix_verb"], verb)[0] for verb in pool]
        out.append(min(options, key=lambda o: len(requires_violations([o], vocab))))
    return out


def find_modal_candidate(rows, vocab):
    """Modals from the modal slot that can go before every row's matrix verb
    without newly breaking a `requires` (e.g. a modal that needs
    matrix_subj_category:third_person, since 'I might think so' isn't a
    standalone ellipsis), or [] - also when a modal is already there."""
    pool = [e["word"] for e in vocab.pool(MODAL_SLOT)]
    if any(_contains(r["sentence"], m) for r in rows for m in pool):
        return []
    before = requires_violations(rows, vocab)
    alternatives = []
    for modal in pool:
        applied = _apply_modal(rows, modal)
        if applied is not None and requires_violations(applied, vocab) <= before:
            alternatives.append(modal)
    return alternatives


def find_person_rename_candidates(rows, person_pool):
    words = [entry["word"] for entry in person_pool]
    present = [w for w in words if any(_contains(r["sentence"], w) for r in rows)]
    return present


def find_pronoun_candidate(rows, person_pool, pronoun_pool):
    """Only works for the matrix subject (not e.g. a content-referenced
    name like "Mary" in "about Mary") - that's the one position we can
    reconjugate correctly; TODO: work for object-position pronoun as well.
    Matches are by number and animacy, not gender. "they" is only offered when every row
    sharing that subject is a shape utils.repronoun_subject knows how to
    reconjugate (declarative, negated or not, or polar_question). in the future "they"
    should work with all sentence forms """
    by_word = {entry["word"]: entry for entry in person_pool}
    subj_rows = {}
    for r in rows:
        if r["matrix_subj"] in by_word and _contains(r["sentence"], r["matrix_subj"]):
            subj_rows.setdefault(r["matrix_subj"], []).append(r)
    if not subj_rows:
        return None
    word = random.choice(list(subj_rows))
    entry = by_word[word]
    matches = [p for p in pronoun_pool if p["number"] == entry["number"] and p["animate"] == entry["animate"]]
    if not all(r["matrix_type"] in ("declarative", "polar_question") for r in subj_rows[word]):
        matches = [p for p in matches if p["word"] != "they"]
    if not matches:
        return None
    return word, random.choice(matches)["word"]


def _determiner_pattern(dets, names):
    """One regex over every determiner (longest first, so 'some of the' wins
    over 'the'), each a named group d<i>, followed by its noun. '<person>'s'
    matches any proper name plus 's."""
    name_alt = "|".join(re.escape(n) for n in names)
    branches = []
    for i, det in sorted(enumerate(dets), key=lambda item: -len(item[1]["word"])):
        body = re.escape(det["word"]).replace(re.escape("<person>"), f"(?:{name_alt})")
        branches.append(f"(?P<d{i}>{body})")
    return re.compile(r"\b(?:" + "|".join(branches) + r")\s+(?P<noun>[A-Za-z]+)", re.IGNORECASE)


def _determiner_fits(det, noun_entry, rows, vocab):
    """A determiner's `number` (sg/pl) must match its noun's - 'a' only with
    singular nouns, 'all of the' only with plural ones; blank takes either.
    The determiner's own `requires` (e.g. countable:1) is checked against its
    noun's vocabulary entry. A noun with no entry (e.g. 'cookies') has no known
    number and can't satisfy a vocabulary-column requirement, so it only takes
    determiners with a blank number and no such requirement."""
    if det["number"] in ("sg", "pl") and not (noun_entry and noun_entry["number"] == det["number"]):
        return False
    context = [noun_entry] if noun_entry else []
    return all(
        requirement_met(column, values, r, r["sentence"], vocab, context)
        for r in rows for column, values in parse_requires(det["requires"]).items()
    )


def find_determiner_candidates(rows, vocab):
    """{'the keys': ['my keys', "Sarah's keys", ...]} - every determiner+noun
    phrase in `rows` mapped to the phrases the same noun could take instead.
    Persons' role nouns ('the man') are skipped: the determiner is part of
    that person entry, not a slot of its own."""
    dets = vocab.pool(DETERMINER_SLOT)
    persons = vocab.pool("person")
    names = [e["word"] for e in persons if not e["word"].startswith("the ")]
    if not dets:
        return {}
    pattern = _determiner_pattern(dets, names)
    role_nouns = {e["word"].lower() for e in persons}
    found = {}
    for r in rows:
        for m in pattern.finditer(r["sentence"]):
            if m.group(0).lower() in role_nouns or m.group(0) in found:
                continue
            det = next(d for i, d in enumerate(dets) if m.group(f"d{i}") is not None)
            noun = m.group("noun")
            affected = [row for row in rows if _contains(row["sentence"], m.group(0))]
            unused_names = [n for n in names if not any(_contains(row["sentence"], n) for row in rows)]
            alternatives = []
            for other in dets:
                if other is det or not _determiner_fits(other, vocab.noun(noun), affected, vocab):
                    continue
                if "<person>" in other["word"]:
                    alternatives.extend(other["word"].replace("<person>", n) + " " + noun for n in unused_names)
                else:
                    alternatives.append(other["word"] + " " + noun)
            if alternatives:
                found[m.group(0)] = alternatives
    return found


def _present_tensed(row):
    """`row`'s sentence normalized to present tense, via utils.change_tense,
    so embedded-clause detection/substitution can work against
    vocabulary.csv's present-tense-canonical clause forms (e.g. 'it is
    raining', 'the rumor is true'). No-op when the row is already present tense."""
    if row["tense"] == "present":
        return row["sentence"]
    reverted = utils.change_tense(row["sentence"], row["matrix_subj"], row["matrix_verb"], row["matrix_subj_category"], row["tense"], "present", row["matrix_type"])
    return reverted if reverted is not None else row["sentence"]


def _present_clauses(rows, vocab):
    """embedded_clause / wh_question entries whose text appears in at least one row."""
    return [e for slot in CLAUSE_SLOTS for e in vocab.pool(slot) if any(_contains(_present_tensed(r), e["word"]) for r in rows)]


def _wh_complementizer(rows, vocab):
    """The one wh-complementizer (where/when/why) `rows` share, else None."""
    current = {_row_value(r, "complementizer", vocab) for r in rows} & vocab.wh_complementizers
    return next(iter(current)) if len(current) == 1 else None


def find_complementizer_candidate(rows, vocab):
    """(current wh-word, alternatives): a wh-complementizer can change when
    an embedded clause in the rows lists several via its `requires`
    (e.g. 'Mary hid the keys' requires complementizer:where,when,why). The
    alternatives are the ones every such clause allows and no other
    `requires` objects to."""
    allowed = None
    for entry in _present_clauses(rows, vocab):
        values = parse_requires(entry["requires"]).get("complementizer")
        if values:
            allowed = values if allowed is None else allowed & values
    current = _wh_complementizer(rows, vocab)
    if not allowed or current not in allowed:
        return None
    before = requires_violations(rows, vocab)
    alternatives = [
        c for c in sorted((allowed - {current}) & vocab.wh_complementizers)
        if requires_violations(_apply_complementizer(rows, current, c, vocab), vocab) <= before
    ]
    return (current, alternatives) if alternatives else None


def find_embedded_clause_swap(rows, vocab):
    """(old clause, new clause, (old wh, new wh) or None) for a random
    swappable clause, or None - an embedded_clause is swapped for another
    embedded_clause, a mini-discourse's wh_question for another wh_question.
    A clause whose `requires` the rows
    already satisfy can be swapped as-is; one that lists complementizers
    (e.g. 'Mary hid the keys' can ask where/when/why, 'Mary ate the cookies'
    only when/why) can also be swapped in with the rows' wh-complementizer
    changed to any other one it allows, each equally likely."""
    present = _present_clauses(rows, vocab)
    if not present:
        return None
    old = present[0]["word"]
    before = requires_violations(rows, vocab)
    current = _wh_complementizer(rows, vocab)
    options = {}
    for entry in vocab.pool(present[0]["slot"]):
        new = entry["word"]
        if new == old:
            continue
        swapped = _apply_embedded_clause(rows, old, new)
        if requires_violations(swapped, vocab) <= before:
            options.setdefault(new, []).append(None)
        # even a clause that fits the current wh-word is offered with the others it
        # allows, or 'Mary hid the keys' swapped in for 'the keys are' would always
        # keep 'where' and 'Does John know why Mary hid the keys?' would rarely occur
        allowed = parse_requires(entry["requires"]).get("complementizer") or set()
        for comp in sorted((allowed - {current}) & vocab.wh_complementizers) if current else []:
            adapted = _apply_complementizer(swapped, current, comp, vocab)
            if requires_violations(adapted, vocab) <= before:
                options.setdefault(new, []).append((current, comp))
    if not options:
        return None
    new = random.choice(sorted(options))
    return old, new, random.choice(options[new])


def gather_candidates(rows, vocab):
    """All applicable substitution candidates for this group's rows, keyed
    by an arbitrary candidate id -> (apply function, label)."""
    candidates = {}

    for slot in SIMPLE_SLOTS:
        for word, alternatives in find_simple_candidates(rows, vocab.pool(slot), vocab).items():
            new_word = random.choice(alternatives)
            candidates[f"{slot}:{word}"] = (
                lambda rs, w=word, nw=new_word: _apply_simple(rs, w, nw),
                f"{slot}: {word}->{new_word}",
            )

    for phrase, alternatives in find_determiner_candidates(rows, vocab).items():
        new_phrase = random.choice(alternatives)
        candidates[f"determiner:{phrase}"] = (
            lambda rs, p=phrase, np=new_phrase: _apply_simple(rs, p, np),
            f"determiner: {phrase}->{new_phrase}",
        )

    complementizer_choice = find_complementizer_candidate(rows, vocab)
    if complementizer_choice:
        old, alternatives = complementizer_choice
        new = random.choice(alternatives)
        candidates["complementizer"] = (
            lambda rs, o=old, n=new: _apply_complementizer(rs, o, n, vocab),
            f"complementizer: {old}->{new}",
        )

    control_verb_choice = find_control_verb_candidate(rows, vocab)
    if control_verb_choice:
        old, alternatives = control_verb_choice
        new = random.choice(alternatives)
        candidates[CONTROL_VERB_SLOT] = (
            lambda rs, o=old, n=new: _apply_control_verb(rs, o, n),
            f"{CONTROL_VERB_SLOT}: {old}->{new}",
        )

    modal_choices = find_modal_candidate(rows, vocab)
    if modal_choices:
        modal = random.choice(modal_choices)
        candidates[MODAL_SLOT] = (
            lambda rs, m=modal: _apply_modal(rs, m) or rs,
            f"{MODAL_SLOT}: {modal}",
        )

    person_pool = vocab.pool("person")
    pronoun_pool = vocab.pool("pronoun")
    rename_present = find_person_rename_candidates(rows, person_pool)
    if rename_present:
        pool_words = [e["word"] for e in person_pool]
        available = [w for w in pool_words if w not in rename_present]
        if available:
            n = min(len(rename_present), len(available))
            new_words = random.sample(available, n)
            mapping = dict(zip(rename_present[:n], new_words))
            candidates["person:rename"] = (
                lambda rs, m=mapping: _apply_mapping(rs, m),
                "person: " + "; ".join(f"{k}->{v}" for k, v in mapping.items()),
            )
    pronoun_choice = find_pronoun_candidate(rows, person_pool, pronoun_pool)
    if pronoun_choice:
        word, pronoun = pronoun_choice
        candidates["person:pronoun"] = (
            lambda rs, w=word, p=pronoun: _apply_pronoun(rs, w, p),
            f"person: {word}->{pronoun}",
        )

    return candidates


def _apply_simple(rows, old, new):
    return [{**r, "sentence": _replace_all(r["sentence"], old, new)} for r in rows]


def _apply_control_verb(rows, old, new):
    """Swap matrix verb `old` for `new` in every row whose matrix_verb it is, each
    form for its counterpart (starts->investigates, started->investigated, bare
    start->investigate), and update matrix_verb."""
    old_forms, new_forms = utils.VERB_FORMS[old], utils.VERB_FORMS[new]
    pairs = [*zip(old_forms["present"], new_forms["present"]), (old_forms["past"], new_forms["past"]), (old_forms["bare"], new_forms["bare"])]
    new_rows = []
    for r in rows:
        if r["matrix_verb"] != old:
            new_rows.append(r)
            continue
        sentence = r["sentence"]
        for old_form, new_form in dict(pairs).items():
            sentence = _replace_all(sentence, old_form, new_form)
        new_rows.append({**r, "sentence": sentence, "matrix_verb": new})
    return new_rows


def _apply_modal(rows, modal):
    """`modal` before the matrix verb of every row, or None if any row isn't a
    shape utils.add_modal handles (e.g. its subject was already made 'they' -
    'They think so' has no 'thinks' to find), so a set is never half-modalized."""
    new_rows = []
    for r in rows:
        new_sentence = utils.add_modal(r["sentence"], r["matrix_verb"], r["matrix_subj_category"], r["tense"], r["matrix_type"], r["negation"], modal)
        if new_sentence is None:
            return None
        new_rows.append({**r, "sentence": new_sentence})
    return new_rows


def _apply_embedded_clause(rows, old, new):
    """Substitute the embedded clause on the present-tensed form of each row
    (matching vocabulary.csv's present-tense-canonical entries), then reapply change_tense."""
    new_rows = []
    for r in rows:
        substituted = _replace_all(_present_tensed(r), old, new)
        if r["tense"] == "present":
            new_sentence = substituted
        else:
            new_sentence = utils.change_tense(substituted, r["matrix_subj"], r["matrix_verb"], r["matrix_subj_category"], "present", r["tense"], r["matrix_type"])
            if new_sentence is None:
                new_sentence = substituted
        new_rows.append({**r, "sentence": new_sentence})
    return new_rows


def _apply_complementizer(rows, old, new, vocab):
    """Swap wh-complementizer `old` for `new` in every row it's the wh-word
    of - embedded ('Does John know where...') and fronted ('Where does John
    know...') alike, so a factive island's whole assertion set keeps asking
    about the same thing."""
    new_rows = []
    for r in rows:
        if _row_value(r, "complementizer", vocab) != old:
            new_rows.append(r)
            continue
        updates = {"sentence": _replace_all(r["sentence"], old, new)}
        if r["complementizer"] == old:
            updates["complementizer"] = new
        new_rows.append({**r, **updates})
    return new_rows


def _apply_clause_swap(rows, swap, vocab):
    old, new, complementizer_change = swap
    rows = _apply_embedded_clause(rows, old, new)
    if complementizer_change:
        rows = _apply_complementizer(rows, *complementizer_change, vocab)
    return rows


def _apply_pronoun(rows, word, pronoun):
    """Like _apply_mapping, also updates `matrix_subj` for the rows whose
    subject was actually swapped"""
    new_rows = []
    for r in rows:
        if r["matrix_subj"] == word:
            new_sentence = utils.repronoun_subject(r["sentence"], word, pronoun, r["matrix_verb"], r["tense"], r["matrix_type"], r["negation"])
            if new_sentence is None:
                new_rows.append(r)
            else:
                new_rows.append({**r, "sentence": new_sentence, "matrix_subj": pronoun})
        else:
            new_rows.append({**r, "sentence": _replace_all(r["sentence"], word, pronoun)})
    return new_rows


def _apply_mapping(rows, mapping):
    """Renames a person word wherever it appears in the sentence text, and
    also updates `matrix_subj` when the renamed word was a row's own
    matrix_subj - otherwise that column goes stale (still says "John") even
    though the sentence now says "Christopher", which would then confuse
    find_pronoun_candidate/_apply_pronoun on a later pass."""
    new_rows = []
    for r in rows:
        sentence = r["sentence"]
        for old, new in mapping.items():
            sentence = _replace_all(sentence, old, new)
        matrix_subj = mapping.get(r["matrix_subj"], r["matrix_subj"])
        new_rows.append({**r, "sentence": sentence, "matrix_subj": matrix_subj})
    return new_rows


def clean_sentence(sentence):
    """Collapse runs of whitespace and drop leading/trailing space."""
    return re.sub(r" +", " ", sentence).strip()


def _capitalize_first(rows):
    cleaned = [clean_sentence(r["sentence"]) for r in rows]
    return [{**r, "sentence": s[:1].upper() + s[1:]} for r, s in zip(rows, cleaned)]


def make_lexical_variant(rows, vocab, condition, settings):
    """One lexically-varied copy of an assertion set. The embedded clause
    (conditions with free_embedded_clause) goes first, with probability
    `embedded_clause_swap_prob`, so that everything after it - determiners,
    wh-words, mishap verbs.. - varies the clause that's actually there, the
    original or the new one. Then a random min_slots_modified..
    max_slots_modified of the other slots, determiners before the nouns
    they're attached to (a noun swapped first would leave the determiner's
    phrase unfindable). Each is re-checked against `requires` as it's applied,
    since the choices were made independently of one another."""
    if condition.get("free_embedded_clause") and random.random() < settings["embedded_clause_swap_prob"]:
        swap = find_embedded_clause_swap(rows, vocab)
        if swap:
            rows = _apply_clause_swap(rows, swap, vocab)
    candidates = gather_candidates(rows, vocab)
    if candidates:
        lo = min(settings["min_slots_modified"], len(candidates))
        hi = min(settings["max_slots_modified"], len(candidates))
        chosen = random.sample(list(candidates.items()), random.randint(lo, hi))
        chosen.sort(key=lambda item: not item[0].startswith("determiner:"))
        for _, (apply_fn, _label) in chosen:
            varied = apply_fn(rows)
            if requires_violations(varied, vocab) <= requires_violations(rows, vocab):
                rows = varied
    if condition.get("followup_agreement"):
        rows = [agree_followup(r, vocab) for r in rows]
    return _capitalize_first(rows)


# times make_lexical_variant is retried for each variant before giving up on that set
MAX_VARIANT_ATTEMPTS = 500


def _repeats_person(rows, vocab):
    """True if some row names the same person twice ('Did Olivia hide Olivia's keys?',
    'Where does Mary think Mary hid the keys?')."""
    return any(
        len(re.findall(r"\b" + re.escape(e["word"]) + r"\b", r["sentence"], re.IGNORECASE)) > 1
        for r in rows for e in vocab.pool("person")
    )


def _fresh(rows, used):
    """True if none of `rows`' sentences is in `used` or repeated among them."""
    sentences = [r["sentence"] for r in rows]
    return len(set(sentences)) == len(sentences) and used.isdisjoint(sentences)


def _new_variant(rows, used, vocab, condition, settings, exclusions=()):
    """A lexical variant of `rows` with no sentence already in `used` (and adds
    them), no person named twice in a sentence, and matching none of `exclusions`
    (e.g. a swapped-in clause bringing a wh-word the condition excludes), or None
    if MAX_VARIANT_ATTEMPTS tries produced none."""
    for _ in range(MAX_VARIANT_ATTEMPTS):
        variant = make_lexical_variant(rows, vocab, condition, settings)
        if _fresh(variant, used) and not _repeats_person(variant, vocab) and matching_exclusion(variant, exclusions, vocab) is None:
            used.update(r["sentence"] for r in variant)
            return variant
    return None


def make_distinct_variants(sets, vocab, condition, settings, n, used, kept, base_kept, exclusions=()):
    """Lexical variants for each of a condition's assertion `sets`, none sharing a
    sentence with anything in `used` (every sentence already written, which each
    new variant's join): `n` per set (at least 1 for a set whose base copy isn't in
    `base_kept`, standing in for it), then more, one set at a time round-robin,
    until the condition has settings["min_sets"] sets in total counting the base
    copies. Only sets marked in `kept` get variants - the others are dropped by
    `exclusions` anyway. A set with too few slots to vary just gets fewer variants
    - possibly none - and stops being drawn from once it can't produce a new one."""
    variants = [[] for _ in sets]
    quota = [n if b else max(n, 1) for b in base_kept]
    open_sets = [i for i in range(len(sets)) if kept[i]]
    total = sum(k and b for k, b in zip(kept, base_kept))
    round_ = 0
    while open_sets and (round_ < max(quota[i] for i in open_sets) or total < settings["min_sets"]):
        for i in list(open_sets):
            if round_ >= quota[i] and total >= settings["min_sets"]:
                continue
            variant = _new_variant(sets[i], used, vocab, condition, settings, exclusions)
            if variant is None:
                open_sets.remove(i)
                continue
            variants[i].append(variant)
            total += 1
        round_ += 1
    return variants


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

STRUCTURAL_DIMENSIONS = ["tense", "negation", "matrix_subj_category", "matrix_type"]


def already_varies(group_df, dimension):
    """True if the group's own base rows already differ along `dimension`
    (e.g. GRP010's Slifting rows separately author both matrix_subj_category
    values). Auto-generating that dimension on top would duplicate what's
    already there, so it's treated the same as a comparison_type - already
    covered, skip."""
    return group_df[dimension].nunique() > 1


def partition_by_dimensions(rows, dims):
    """Split `rows` into the actual 4/6-sentence assertion-forming sets - one
    per distinct combination of `dims` (the structural dimensions this
    condition auto-generates, e.g. tense/person/matrix_type). Lexical
    variation is then chosen fresh per partition, not once for the whole
    group_id, so different tense/person/etc. combinations get independently
    varied instead of all sharing one substitution."""
    partitions = {}
    for r in rows:
        key = tuple(r.get(d) for d in dims)
        partitions.setdefault(key, []).append(r)
    return list(partitions.values())


# Abbreviations for unique_id - only the human-readability layer
PERSON_ABBREV = {"first_person": "1p", "second_person": "2p", "third_person": "3p"}
TENSE_ABBREV = {"present": "pres", "past": "past"}
NEGATION_ABBREV = {"no": "aff", "yes": "neg"}
MATRIX_TYPE_ABBREV = {"declarative": "decl", "polar_question": "pol", "wh_question": "wh"}
DIMENSION_ABBREV = {
    "matrix_subj_category": PERSON_ABBREV,
    "tense": TENSE_ABBREV,
    "negation": NEGATION_ABBREV,
    "matrix_type": MATRIX_TYPE_ABBREV,
}


def make_unique_id(row, code, partition_dims, axis_tags, variant_id):
    """A human-readable identifier for the assertion-forming set (partition +
    axis copy + lexical variant) of a seed this row belongs to, e.g.
    "cpq_s1_3p_pres_aff_decl_that_base". Doubles as create_pairs.py's entire
    grouping key: it already excludes comparison_types (matrix_verb,
    embedded_type still vary *within* one unique_id's rows, which is exactly
    what pairing needs) and includes everything that must stay aligned
    across a differences assertion's 4/6 sentences."""
    parts = [code, f"s{row['seed_id']}"]
    for dim in partition_dims:
        abbrev = DIMENSION_ABBREV.get(dim, {})
        parts.append(abbrev.get(row.get(dim), row.get(dim)))
    parts.extend(axis_tags)
    parts.append(variant_id)
    return "_".join(str(p) for p in parts)


# (condition code, reason) -> base sets dropped by that config.json exclusion
EXCLUDED = collections.Counter()


def condition_exclusions(condition, key="exclusions"):
    """config.json's `exclusions` (or `row_exclusions`) for a condition: a list of
    {"match": {column: value or [values], ..}, "reason": ".."}. Raises on an entry
    without both."""
    exclusions = condition.get(key, [])
    for exclusion in exclusions:
        if not exclusion.get("match") or not exclusion.get("reason"):
            raise ValueError(f"config.json, {condition.get('code')}: {key} entry {exclusion!r} needs a non-empty match and reason")
    return exclusions


def _matches(row, match, vocab):
    """Each of `match`'s columns equals the row's value (or lists it), where a fronted
    wh-word counts as the row's complementizer (see _row_value)."""
    return all(
        _row_value(row, column, vocab) in (value if isinstance(value, list) else [value])
        for column, value in match.items()
    )


def matching_exclusion(rows, exclusions, vocab):
    """The first of `exclusions` that some row of the set matches, or None. One
    matching row drops the whole set, since the set is one assertion."""
    for exclusion in exclusions:
        if any(_matches(r, exclusion["match"], vocab) for r in rows):
            return exclusion
    return None


def build_variants(sentences_df, config, vocab, variant_config, n_lexical_variants=2):
    """Every condition's sets (base copies, then lexical variants) as output rows. No
    sentence is written twice: a base copy sharing a sentence with an earlier one (an
    axis copy's untoggled rows, e.g. the 'whether' rows of a that-deleted CP + Q set)
    is dropped, though its lexical variants, which must be all-new, are kept."""
    conditions = config["conditions"]
    SKIPPED.clear()
    EXCLUDED.clear()
    out_rows = []
    used = set()
    for group_id, group_df in sentences_df.groupby("group_id", sort=False):
        group_rows = group_df.to_dict("records")
        condition = None
        for row in group_rows:
            condition = condition_for_row(conditions, row) or condition
        condition = condition or {}
        code = condition.get("code", group_id)
        manipulated_types = condition.get("manipulated_types", [])
        comparison_types = condition.get("comparison_types", [])
        settings = variation_settings(variant_config, condition)
        exclusions = condition_exclusions(condition)
        row_exclusions = condition_exclusions(condition, "row_exclusions")

        sets = []  # (partition_dims, axis_tags, rows), over every seed of the condition
        for _, seed_df in group_df.groupby("seed_id", sort=False):
            effective_manipulated_types = [
                d for d in manipulated_types
                if d not in STRUCTURAL_DIMENSIONS or not already_varies(seed_df, d)
            ]
            partition_dims = [d for d in effective_manipulated_types if d in STRUCTURAL_DIMENSIONS]
            structural_rows = []
            for row in seed_df.to_dict("records"):
                structural_rows.extend(expand_structural(row, effective_manipulated_types, comparison_types))
            structural_rows = fit_control_verbs(structural_rows, vocab)
            if condition.get("followup_agreement"):
                structural_rows = [agree_followup(r, vocab) for r in structural_rows]
            # row_exclusions drop single rows (e.g. a control row) rather than whole sets
            structural_rows = [r for r in structural_rows if not any(_matches(r, e["match"], vocab) for e in row_exclusions)]
            sets.extend(
                (partition_dims, axis_tags, part_rows)
                for axis_tags, axis_rows in duplicate_for_axes(structural_rows, manipulated_types, comparison_types)
                for part_rows in partition_by_dimensions(axis_rows, partition_dims)
            )
        excluded = [matching_exclusion(rows, exclusions, vocab) for *_, rows in sets]
        for exclusion in filter(None, excluded):
            EXCLUDED[(code, exclusion["reason"])] += 1
        kept = [e is None for e in excluded]
        base_kept = []
        for keep, (*_, rows) in zip(kept, sets):
            base_kept.append(keep and _fresh(rows, used))
            if base_kept[-1]:
                used.update(r["sentence"] for r in rows)
        all_variants = make_distinct_variants([rows for *_, rows in sets], vocab, condition, settings, n_lexical_variants, used, kept, base_kept, exclusions)
        for (partition_dims, axis_tags, part_rows), variants, keep, keep_base in zip(sets, all_variants, kept, base_kept):
            if not keep:
                continue
            variant_sets = ([("base", part_rows)] if keep_base else []) + [(f"variant_{i}", v) for i, v in enumerate(variants, start=1)]
            for variant_id, variant_rows in variant_sets:
                for r in variant_rows:
                    uid = make_unique_id(r, code, partition_dims, axis_tags, variant_id)
                    out_rows.append({**r, "unique_id": uid, "variant_id": variant_id})

    for i, row in enumerate(out_rows, start=1):
        row["sent_id"] = i
    return out_rows


OUTPUT_COLUMNS = [
    "sent_id", "group_id", "seed_id", "item_in_set", "category", "phenomenon", "subtype", "paradigm",
    "condition", "tense", "negation", "matrix_subj_category", "matrix_subj", "matrix_type",
    "matrix_verb", "embedded_type", "complementizer", "preposition", "continuation", "grammaticality",
    "sentence", "unique_id", "variant_id", "notes",
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="benchmark/data/config.json")
    parser.add_argument("--variant-config", default="benchmark/data/variant_config.json", help="lexical variation settings")
    parser.add_argument("--sentences", default="benchmark/data/sentences.csv")
    parser.add_argument("--vocabulary", default="benchmark/data/vocabulary.csv")
    parser.add_argument("--output", default="benchmark/data/sentences_with_variants.csv")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-variants", type=int, default=2, help="lexically-varied copies generated per assertion set, on top of the base copy (more where variant_config.json's min_sets asks)")
    args = parser.parse_args()

    random.seed(args.seed)
    config = load_config(args.config)
    variant_config = load_config(args.variant_config)
    sentences_df = load_sentences(args.sentences)
    vocab = Vocabulary(load_vocabulary(args.vocabulary), sentences_df)
    for warning in vocab.warnings:
        print(f"warning: {warning}", file=sys.stderr)

    rows = build_variants(sentences_df, config, vocab, variant_config, n_lexical_variants=args.n_variants)
    for (group_id, dimension, matrix_type), n in sorted(SKIPPED.items()):
        print(f"warning: {group_id}: couldn't apply {dimension} to {matrix_type} rows ({n}x), left unchanged", file=sys.stderr)
    for (code, reason), n in sorted(EXCLUDED.items()):
        print(f"{code}: excluded {n} base sets - {reason}", file=sys.stderr)
    pd.DataFrame(rows).reindex(columns=OUTPUT_COLUMNS).to_csv(args.output, index=False)
    n_ids = len({row["variant_id"] for row in rows}) if rows else 0
    print(f"Wrote {len(rows)} rows ({n_ids} distinct variant_id labels) to {args.output}")


if __name__ == "__main__":
    main()
