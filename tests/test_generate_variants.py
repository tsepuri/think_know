import pandas as pd

from benchmark.scripts import generate_variants as gv

VOCAB = pd.DataFrame({
    "word": ["start", "investigate", "like", "rumor", "secret", "where", "when"],
    "slot": ["control_verb", "control_verb", "control_verb", "content_noun", "content_noun", "complementizer", "complementizer"],
    "investigable": ["", "", "", "1", "1", "", ""],
    "requires": ["tense:past", "investigable:1", "tense:present", "", "matrix_verb:think,know,investigate,like", "", ""],
    "notes": [""] * 7,
})


def _row(sentence, **kw):
    return {"condition": "control", "tense": "present", "matrix_type": "declarative", "complementizer": "none",
            "matrix_subj_category": "third_person", "matrix_verb": "investigate", "sentence": sentence, **kw}


def _vocab(rows):
    return gv.Vocabulary(VOCAB, pd.DataFrame(rows))


def test_fit_control_verbs():
    """Past takes start unless the noun can't be started (secret); present takes
    investigate for an investigable noun, else like."""
    rows = [_row("John investigated the rumor.", tense="past"), _row("John investigated the secret.", tense="past"),
            _row("John investigates the rumor."), _row("John investigates the song.")]
    fitted = gv.fit_control_verbs(rows, _vocab(rows))
    assert [r["sentence"] for r in fitted] == [
        "John started the rumor.", "John investigated the secret.", "John investigates the rumor.", "John likes the song."]


def test_matching_exclusion_counts_fronted_wh_word():
    """A fronted 'When' is the row's complementizer, so the whole set is excluded."""
    rows = [_row("When does John know Mary hid the keys?", matrix_type="wh_question", matrix_verb="know"),
            _row("Does John know when Mary hid the keys?", matrix_type="polar_question", matrix_verb="know", complementizer="when")]
    exclusion = {"match": {"complementizer": "when"}, "reason": "matrix attachment"}
    vocab = _vocab(rows)
    assert gv.matching_exclusion(rows[:1], [exclusion], vocab) is exclusion
    assert gv.matching_exclusion([_row("Where does John know Mary hid the keys?", matrix_type="wh_question")], [exclusion], vocab) is None


def test_list_match_drops_any_listed_value():
    """A list in a match takes any of its values: 2p and 3p control rows match, 1p doesn't."""
    match = {"condition": "control", "matrix_subj_category": ["second_person", "third_person"]}
    rows = [_row("You guess.", matrix_subj_category="second_person"), _row("I guess.", matrix_subj_category="first_person")]
    vocab = _vocab(rows)
    assert [gv._matches(r, match, vocab) for r in rows] == [True, False]


def test_generated_sentences_are_unique():
    """sentences_with_variants.csv never repeats a sentence or names one person twice in a sentence."""
    sentences = pd.read_csv("benchmark/data/sentences_with_variants.csv", dtype=str, keep_default_na=False)
    vocab = pd.read_csv("benchmark/data/vocabulary.csv", dtype=str, keep_default_na=False)
    assert not sentences.sentence.duplicated().any()
    persons = gv.Vocabulary(vocab, sentences)
    assert gv._repeats_person([{"sentence": "A: Did Olivia hide Olivia's keys?"}], persons)
    assert not gv._repeats_person(sentences.to_dict("records"), persons)


PERSON_VOCAB = pd.DataFrame({
    "word": ["John", "Mary", "the teacher"], "slot": ["person"] * 3, "gender": ["M", "F", "any"],
    "requires": [""] * 3, "notes": [""] * 3,
})


def _followup_row(sentence, **kw):
    return {"tense": "present", "matrix_subj_category": "third_person", "matrix_subj": "John", "sentence": sentence, **kw}


def test_agree_followup_tense_and_reply():
    """A past row's follow-up goes past, and B's reply tracks A's subject's person and gender."""
    rows = [_followup_row("A: Mary knows that it is raining. B: No, he doesn't.", matrix_subj="Mary")]
    vocab = gv.Vocabulary(PERSON_VOCAB, pd.DataFrame(rows))
    agree = lambda s, **kw: gv.agree_followup(_followup_row(s, **kw), vocab)["sentence"]
    assert agree("John thought it was raining, and it is not raining.", tense="past") == "John thought it was raining, and it was not raining."
    assert agree("John didn't know the keys were in the car. They are in the car.", tense="past") == "John didn't know the keys were in the car. They were in the car."
    assert agree(rows[0]["sentence"], matrix_subj="Mary") == "A: Mary knows that it is raining. B: No, she doesn't."
    assert agree("A: you know that it is raining. B: No, he doesn't.", matrix_subj="you", matrix_subj_category="second_person") == "A: You know that it is raining. B: No, I don't."
    assert agree("A: The teacher knows that it is raining. B: No, he doesn't.", matrix_subj="the teacher") == "A: The teacher knows that it is raining. B: No, they don't."
    assert agree("A: John knows that it is raining. B: No, it isn't.") == "A: John knows that it is raining. B: No, it isn't."


def test_negated_matrix_changes_person_and_tense():
    """Negated declaratives agree on do-support."""
    import utils
    assert utils.change_person("John doesn't know it is raining.", "John", "know", "third_person", "first_person", "present", "declarative", "yes") == ("I don't know it is raining.", "I")
    assert utils.change_tense("John doesn't know it is raining.", "John", "know", "third_person", "present", "past", "declarative", "yes") == "John didn't know it was raining."
