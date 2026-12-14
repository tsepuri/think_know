from scripts.eval import split_followup


def test_split_followup():
    cases = [
        ("John knows it is raining, and it is not raining.", "sem/prag", " and it is not raining."),
        ("It is not raining, but John knows it is raining.", "sem/prag", " but John knows it is raining."),
        ("A: It is raining. B: Does John know it is raining?", "sem/prag", " Does John know it is raining?"),
        ("John doesn't know it is raining. It is raining.", "sem/prag", " It is raining."),
        ("A: Where are my keys? B: I don't know.", "syntax", " I don't know."),
    ]
    for text, category, target in cases:
        context, got = split_followup(text, category)
        assert context + got == text and got == target


def test_single_sentence_scored_whole():
    # a comma clause only splits in sem/prag items
    assert split_followup("It's raining, I think.", "both") == ("", "It's raining, I think.")
    assert split_followup("John knows it, and Mary knows it.", "syntax")[0] == ""
