from minimalist_rag.evidence import check_quote


def test_verbatim_quote_found_with_page(session):
    r = check_quote("the problem is not cheating but validity", session.store.documents)
    assert (r.status, r.source, r.page) == ("verbatim", "source_a_assessment_redesign", 1)


def test_case_punctuation_and_curly_quotes_are_ignored(session):
    r = check_quote("“The Problem is NOT cheating, but validity”", session.store.documents)
    assert r.status == "verbatim"


def test_small_typos_are_a_close_match(session):
    r = check_quote("the problem isnt cheating but validity", session.store.documents)
    assert r.status == "close" and r.page == 1


def test_invented_quote_is_not_found(session):
    r = check_quote("AI will replace all university teachers within five years", session.store.documents)
    assert r.status == "not_found" and r.source is None


def test_page_two_is_reported(session):
    r = check_quote("time poverty, not only motivation, shapes how the tools are used", session.store.documents)
    assert (r.source, r.page) == ("source_b_student_perspectives", 2)


def test_search_can_be_limited_to_one_source(session):
    r = check_quote("the problem is not cheating but validity", session.store.documents,
                    source="source_b_student_perspectives")
    assert r.status != "verbatim"


def test_too_short_to_check(session):
    assert check_quote("validity", session.store.documents).status == "not_found"
