import pytest

from minimalist_rag.metrics import has_follow_up, turn_compliance
from minimalist_rag.moves import find_leakage, move_rule_violations, parse_turn
from minimalist_rag.tutor import PROMPT_DIR, TASK_STEPS, DialogicTutor, TutorState, load_modules
from tests.conftest import RecordingLLM

# --- study prompts ----------------------------------------------------------

def test_shared_study_modules_are_identical_across_conditions():
    for name in ("20_adaptive_guidance", "30_task_steps"):
        assert (PROMPT_DIR / "minimalist" / f"{name}.md").read_text() == (PROMPT_DIR / "baseline" / f"{name}.md").read_text()


def test_baseline_lacks_discourse_architecture_and_annotations():
    minimalist, baseline = load_modules("minimalist"), load_modules("baseline")
    assert set(minimalist) - set(baseline) == {"10_discourse_architecture", "45_annotation_format"}
    assert "Move Rules" in minimalist["10_discourse_architecture"]
    assert not any("Annotate" in text for text in baseline.values())


def test_app_additions_are_shared_and_come_after_study_modules():
    for condition in ("minimalist", "baseline"):
        names = list(load_modules(condition))
        assert names[-2:] == ["50_source_grounding", "60_step_tracking"]


def test_task_steps_match_the_prompt():
    text = (PROMPT_DIR / "minimalist" / "30_task_steps.md").read_text()
    assert len(TASK_STEPS) == 10 and "10. Instruct users to write the final macro-themes" in text


# --- move parsing -------------------------------------------------------------

def test_parse_annotations_and_step_control():
    parsed = parse_turn("[F-A] What links these ideas?\n[NEXT-STEP: 7]")
    assert [m.tag for m in parsed.moves] == ["F-A"]
    assert parsed.next_step == 7
    assert parsed.text == "What links these ideas?"


@pytest.mark.parametrize("line", ["[F-In] Why?", "**[F-In]** Why?", "(F-In) Why?", "F-In: Why?", "[f-in] Why?"])
def test_annotation_variants_are_recognised(line):
    move = parse_turn(line).moves[0]
    assert (move.tag, move.label, move.text) == ("F-IN", "F-In", "Why?")


def test_move_limit_keeps_opening_and_closing_moves():
    parsed = parse_turn("\n".join(f"[EE] Move {i}." for i in range(1, 5)) + "\n[I] Last?", max_moves=3)
    assert parsed.truncated
    assert [m.text for m in parsed.moves] == ["Move 1.", "Move 2.", "Last?"]


def test_baseline_turn_is_kept_whole():
    parsed = parse_turn("Great start! 😊\n\nWhich source will you read first?\n[NEXT-STEP: 2]", None, annotated=False)
    assert len(parsed.moves) == 1 and parsed.next_step == 2
    assert parsed.text == "Great start! 😊\n\nWhich source will you read first?"
    assert has_follow_up(parsed) is None


@pytest.mark.parametrize("raw, problem", [
    ("[I] What is your topic?\n[F-A] Why?", "Initiating Move not alone in its turn"),
    ("[PE] Hello! 😊\n[I] Which source first?", "Initiating Move not alone in its turn"),
    ("[PE] Hello!\n[EE] Just checking.", "Preparatory Exchange as Move 1 but other moves follow"),
    ("[F-A] Why?\n[F-E] How strong is it?", "more than one Follow-up Move"),
])
def test_move_rules_from_the_prompt(raw, problem):
    assert problem in move_rule_violations(parse_turn(raw))


def test_valid_turn_passes_move_rules():
    assert move_rule_violations(parse_turn("[EE] Thanks, that's clear.\n[F-SR] What assumptions shaped that choice?")) == []


def test_leakage_detects_long_copied_spans():
    passage = "From this perspective, cognitive friction is not a problem to avoid. Instead, it is a valuable condition."
    copied = "Remember: from this perspective cognitive friction is not a problem to avoid, instead it is valuable."
    assert find_leakage(copied, [passage])
    assert not find_leakage("Look again at what reading 1 says about friction. What do you notice?", [passage])


# --- compliance metrics -------------------------------------------------------

def test_compliance_flags_praise_closed_questions_and_untagged_output():
    good = turn_compliance(parse_turn("[F-Ex] You're working through this carefully. Why did you group these?"), [])
    assert good.all_pass
    assert not turn_compliance(parse_turn("[F-E] Great idea! Why?"), []).non_evaluative
    closed = turn_compliance(parse_turn("[F-I] Is that the main idea?"), [])
    assert closed.ends_with_question and not closed.open_question
    assert turn_compliance(parse_turn("Just plain text?"), []).annotated_correctly is False


def test_baseline_compliance_skips_minimalist_only_checks():
    check = turn_compliance(parse_turn("Which idea stands out to you? 😊", None, annotated=False), [])
    assert check.annotated_correctly is None and check.follows_move_rules is None and check.all_pass


# --- turns --------------------------------------------------------------------

def test_unknown_condition_rejected(session):
    with pytest.raises(ValueError):
        DialogicTutor(RecordingLLM(), session.retriever, condition="socratic")


def test_state_block_carries_step_passages_map_and_flag(session):
    state = TutorState()
    state.concept_map.add_idea("Friction helps creativity", "cognitive friction is not a problem to avoid", "reading_1")
    session.tutor.respond("My favourite football team won on the weekend and I watched the whole match", state)
    system, messages = session.tutor.llm.calls[-1]
    assert "#Discourse Architecture" in system and "#Source Grounding" in system
    assert "CURRENT STEP: 1." in system and "\nOFF_TOPIC: yes\n" in system
    assert "[P1] (" in system
    assert "#1 [reading_1] Friction helps creativity" in system
    assert messages[-1]["content"].startswith("My favourite football team")


def test_respond_advances_step_and_logs_turn(session):
    session.tutor.llm.reply = "[F-E] How convincing is that quote for your idea?\n[NEXT-STEP: 5]"
    state = TutorState(step=4)
    turn = session.tutor.respond("My quote for reading 1 is that cognitive friction is not a problem to avoid", state)
    assert (turn.step_before, turn.step_after) == (4, 5)
    assert turn.reply == "How convincing is that quote for your idea?"
    log = state.log[-1]
    assert log["moves"] == ["F-E"] and log["passages"] and not log["off_topic"]


def test_out_of_range_step_is_ignored(session):
    session.tutor.llm.reply = "[I] Which source next?\n[NEXT-STEP: 42]"
    state = TutorState()
    session.tutor.respond("ok", state)
    assert state.step == 1


def test_history_keeps_annotated_turns_for_the_model(session):
    state = TutorState()
    session.tutor.respond("Hi, I'm ready to start", state)
    assert state.history[-1]["content"] == "[F-Ex] Why did you choose that idea?"
    assert [m["role"] for m in state.history] == ["user", "assistant"]


def test_baseline_tutor_uses_baseline_prompt_and_raw_text(session):
    llm = RecordingLLM("Which source would you like to start with? 😊")
    tutor = DialogicTutor(llm, session.retriever, session.tutor.settings, "baseline")
    state = TutorState()
    turn = tutor.respond("Hi", state)
    assert "#Discourse Architecture" not in llm.calls[-1][0]
    assert turn.reply == "Which source would you like to start with? 😊"
    assert state.log[-1]["moves"] is None
