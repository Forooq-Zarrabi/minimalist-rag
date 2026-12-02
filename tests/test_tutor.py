import pytest

from minimalist_rag.metrics import turn_compliance
from minimalist_rag.moves import find_leakage, parse_turn
from minimalist_rag.tutor import DialogicTutor, TutorState
from tests.conftest import RecordingLLM

# --- move parsing -------------------------------------------------------------

def test_parse_tagged_moves_and_step_control():
    parsed = parse_turn("[ENCOURAGEMENT] Nice work.\n[INITIATING] Which idea next?\n[NEXT-STEP: 2]")
    assert [m.tag for m in parsed.moves] == ["ENCOURAGEMENT", "INITIATING"]
    assert parsed.next_step == 2
    assert "[" not in parsed.text


def test_move_limit_keeps_opening_and_closing_moves():
    raw = "\n".join(f"[FOLLOW-UP] Move {i}?" for i in range(1, 6))
    parsed = parse_turn(raw, max_moves=3)
    assert parsed.truncated
    assert [m.text for m in parsed.moves] == ["Move 1?", "Move 2?", "Move 5?"]


def test_untagged_output_is_kept_and_flagged():
    parsed = parse_turn("Just some text\nover two lines?")
    assert parsed.moves[0].tag == "UNTAGGED"
    assert parsed.text == "Just some text over two lines?"
    assert not turn_compliance(parsed, []).tagged_correctly


def test_leakage_detects_long_copied_spans():
    passage = "A growing group of assessment designers therefore argues that the problem is not cheating but validity."
    copied = "Remember: a growing group of assessment designers therefore argues that the problem is not cheating."
    assert find_leakage(copied, [passage])
    assert not find_leakage("Look again at what source A says about validity. What do you notice?", [passage])


# --- compliance metrics -------------------------------------------------------

def test_compliance_flags_evaluative_praise_and_closed_questions():
    good = turn_compliance(parse_turn("[ENCOURAGEMENT] You're working carefully.\n[FOLLOW-UP] Why did you group these?"), [])
    assert good.all_pass
    praise = turn_compliance(parse_turn("[ENCOURAGEMENT] Great idea!\n[FOLLOW-UP] Why?"), [])
    assert not praise.non_evaluative
    closed = turn_compliance(parse_turn("[FOLLOW-UP] Is that the main idea?"), [])
    assert closed.ends_with_question and not closed.open_question


# --- prompt composition -------------------------------------------------------

def test_baseline_differs_only_by_discourse_architecture(session):
    minimalist = DialogicTutor(RecordingLLM(), session.retriever, session.tutor.settings, "minimalist")
    baseline = DialogicTutor(RecordingLLM(), session.retriever, session.tutor.settings, "baseline")
    assert set(minimalist.modules) - set(baseline.modules) == {"20_discourse_architecture"}
    state = TutorState()
    retrieval = session.retriever.retrieve("validity")
    assert "DISCOURSE ARCHITECTURE" in minimalist.build_system_prompt(state, retrieval)
    assert "DISCOURSE ARCHITECTURE" not in baseline.build_system_prompt(state, retrieval)


def test_unknown_condition_rejected(session):
    with pytest.raises(ValueError):
        DialogicTutor(RecordingLLM(), session.retriever, condition="socratic")


def test_state_block_carries_step_passages_map_and_flag(session):
    state = TutorState()
    state.concept_map.add_idea("Validity", "the problem is not cheating but validity", "source_a_assessment_redesign")
    session.tutor.respond("My favourite football team won on the weekend and I watched the whole match", state)
    system, messages = session.tutor.llm.calls[-1]
    assert "CURRENT STEP: 1." in system
    assert "OFF_TOPIC: yes" in system
    assert "[P1] (" in system and "p. " in system
    assert "#1 [source_a_assessment_redesign] Validity" in system
    assert messages[-1]["content"].startswith("My favourite football team")


# --- full turns ---------------------------------------------------------------

def test_respond_advances_step_and_logs_turn(session):
    session.tutor.llm.reply = "[FOLLOW-UP] What makes that quote convincing?\n[NEXT-STEP: 2]"
    state = TutorState()
    session.tutor.start(state)
    turn = session.tutor.respond("Source A's main idea is that essays no longer measure thinking", state)
    assert (turn.step_before, turn.step_after, state.step) == (1, 2, 2)
    assert turn.reply == "What makes that quote convincing?"
    log = state.log[-1]
    assert log["moves"] == ["FOLLOW-UP"] and log["passages"] and not log["off_topic"]


def test_out_of_range_step_is_ignored(session):
    session.tutor.llm.reply = "[INITIATING] Shall we continue?\n[NEXT-STEP: 42]"
    state = TutorState()
    session.tutor.respond("ok", state)
    assert state.step == 1


def test_history_keeps_tagged_turns_for_the_model(session):
    state = TutorState()
    session.tutor.start(state)
    session.tutor.respond("Let's start with source C", state)
    assert state.history[-1]["content"].startswith("[FOLLOW-UP]")
    assert [m["role"] for m in state.history] == ["assistant", "user", "assistant"]
