from minimalist_rag.evidence import check_quote

QUOTE = "cognitive friction is not a problem to avoid"


def test_verbatim_quote_found_with_source_and_page(session):
    r = check_quote(QUOTE, session.store.documents)
    assert (r.status, r.source, r.page) == ("verbatim", "reading_1", 1)


def test_case_punctuation_and_curly_quotes_are_ignored(session):
    r = check_quote("\u201cCognitive Friction is NOT a problem, to avoid\u201d", session.store.documents)
    assert r.status == "verbatim"


def test_small_typos_are_a_close_match(session):
    r = check_quote("cognitive friction isnt a problem to avoid", session.store.documents)
    assert r.status == "close" and r.source == "reading_1"


def test_invented_quote_is_not_found(session):
    r = check_quote("cognitive friction is the main source of all human creativity", session.store.documents)
    assert r.status == "not_found" and r.source is None


def test_quote_attributed_to_the_right_reading(session):
    r = check_quote("creativity thrives when people are immersed in a task", session.store.documents)
    assert (r.status, r.source) == ("verbatim", "reading_3")


def test_search_can_be_limited_to_one_source(session):
    assert check_quote(QUOTE, session.store.documents, source="reading_5").status != "verbatim"


def test_too_short_to_check(session):
    assert check_quote("friction", session.store.documents).status == "not_found"
