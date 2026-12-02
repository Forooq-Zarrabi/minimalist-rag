"""The dialogic tutor: composes the Functional Prompt Engineering modules with live state.

Each module is a separate prompt file in ``prompts/``. The ``baseline`` condition drops the
Discourse Architecture module, reproducing the controlled contrast used in the thesis studies.
Keeping modules separate is also the seam for the multi-agent version, where each module can
become its own agent.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .concept_map import ConceptMap
from .config import Settings
from .llm import ChatLLM
from .moves import ParsedTurn, find_leakage, parse_turn
from .retriever import Retrieval, Retriever

Condition = Literal["minimalist", "baseline"]
PROMPT_DIR = Path(__file__).parent / "prompts"
MODULES: dict[Condition, list[str]] = {
    "minimalist": ["00_role_and_format", "10_task_steps", "20_discourse_architecture",
                   "30_adaptive_guidance", "40_source_grounding"],
    "baseline": ["00_role_and_format", "10_task_steps", "30_adaptive_guidance", "40_source_grounding"],
}
TASK_STEPS = [
    "Selecting main ideas from sources.",
    "Finding the supporting quotes as evidence.",
    "Placing ideas and supporting quotes on the concept map.",
    "Checking the sources and concept map for any revisions.",
    "Detecting the conceptual connection among source texts.",
    "Formulating the detected connection under an umbrella term, a macro theme.",
    "Repeating the process to find the broadest macro themes.",
    "Revisiting the main ideas under each macro theme.",
    "Writing the final macro themes on the concept map.",
    "Reconsidering the whole map and creating a super proposition.",
]
OPENING = ParsedTurn(moves=parse_turn(
    "[ENCOURAGEMENT] Welcome! I'm here to think alongside you while you work across your sources; "
    "the ideas and the argument will be yours.\n"
    "[USER-AGENCY] You can start with whichever source you like, and tell me any time you want to change focus.\n"
    "[INITIATING] Which source would you like to begin with, and what do you see as its main idea?"
).moves)


@dataclass
class TutorTurn:
    message: str
    parsed: ParsedTurn
    retrieval: Retrieval
    step_before: int
    step_after: int
    leaks: list[str]
    seconds: float

    @property
    def reply(self) -> str:
        return self.parsed.text

    def to_log(self) -> dict:
        return {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "student": self.message,
            "tutor": self.reply,
            "moves": [m.tag for m in self.parsed.moves],
            "moves_truncated": self.parsed.truncated,
            "step_before": self.step_before,
            "step_after": self.step_after,
            "off_topic": self.retrieval.off_topic,
            "top_relevance": round(self.retrieval.top_score, 3),
            "vocabulary_coverage": round(self.retrieval.coverage, 2),
            "passages": [{"source": h.chunk.source, "page": h.chunk.page, "score": round(h.score, 3)}
                         for h in self.retrieval.hits],
            "source_leakage": self.leaks,
            "latency_s": round(self.seconds, 2),
        }


@dataclass
class TutorState:
    step: int = 1
    history: list[dict] = field(default_factory=list)  # chat messages, assistant turns kept tagged
    concept_map: ConceptMap = field(default_factory=ConceptMap)
    log: list[dict] = field(default_factory=list)


class DialogicTutor:
    def __init__(self, llm: ChatLLM, retriever: Retriever, settings: Settings | None = None,
                 condition: Condition = "minimalist", assistant_name: str = "Minimalist",
                 prompt_dir: Path = PROMPT_DIR, history_window: int = 16) -> None:
        if condition not in MODULES:
            raise ValueError(f"Unknown condition {condition!r}; use one of {list(MODULES)}")
        self.llm = llm
        self.retriever = retriever
        self.settings = settings or Settings()
        self.condition = condition
        self.history_window = history_window
        fmt = {"assistant_name": assistant_name, "max_moves": self.settings.max_moves}
        self.modules = {name: (prompt_dir / f"{name}.md").read_text(encoding="utf-8").format(**fmt)
                        for name in MODULES[condition]}

    def start(self, state: TutorState) -> ParsedTurn:
        state.history.append({"role": "assistant", "content": OPENING.tagged})
        return OPENING

    def build_system_prompt(self, state: TutorState, retrieval: Retrieval) -> str:
        passages = "\n".join(
            f"[P{n}] ({h.chunk.source}, p. {h.chunk.page}) {h.chunk.text}"
            for n, h in enumerate(retrieval.hits, start=1)
        ) or "(no sources loaded)"
        state_block = "\n".join([
            "# STATE (updated every turn)",
            f"CURRENT STEP: {state.step}. {TASK_STEPS[state.step - 1]}",
            f"OFF_TOPIC: {'yes' if retrieval.off_topic else 'no'}",
            f"SOURCES: {', '.join(self.retriever.store.sources) or 'none'}",
            "CONCEPT MAP:",
            state.concept_map.to_prompt(),
            "RETRIEVED PASSAGES:",
            passages,
        ])
        return "\n\n".join([*self.modules.values(), state_block])

    def respond(self, message: str, state: TutorState) -> TutorTurn:
        started = time.perf_counter()
        last_tutor = next((m["content"] for m in reversed(state.history) if m["role"] == "assistant"), "")
        retrieval = self.retriever.retrieve(message, context=parse_turn(last_tutor).text)
        system = self.build_system_prompt(state, retrieval)
        recent = state.history[-self.history_window:]
        raw = self.llm.complete(system, [*recent, {"role": "user", "content": message}])

        parsed = parse_turn(raw, self.settings.max_moves)
        step_before = state.step
        if parsed.next_step and 1 <= parsed.next_step <= len(TASK_STEPS):
            state.step = parsed.next_step
        leaks = find_leakage(parsed.text, [h.chunk.text for h in retrieval.hits])

        state.history += [{"role": "user", "content": message}, {"role": "assistant", "content": parsed.tagged}]
        turn = TutorTurn(message, parsed, retrieval, step_before, state.step, leaks,
                         time.perf_counter() - started)
        state.log.append(turn.to_log())
        return turn
