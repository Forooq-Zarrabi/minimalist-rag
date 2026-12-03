"""The dialogic tutor: composes the study prompts with live state and handles each turn.

``prompts/minimalist`` and ``prompts/baseline`` hold the Minimalist-S3 and Baseline-S3 system
prompts exactly as used in Study 3, split into their Functional Prompt Engineering modules.
``prompts/rag_additions`` holds the two modules this app adds, identical in both conditions.
Keeping modules separate is also the seam for the multi-agent version.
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
CONDITIONS: tuple[Condition, ...] = ("minimalist", "baseline")
PROMPT_DIR = Path(__file__).parent / "prompts"
TASK_STEPS = [
    "Locate and review multiple sources related to the research topic.",
    "Evaluate each source's credibility and relevance.",
    "Identify the main ideas (themes) in each source.",
    "Identify supporting quotes for each main idea.",
    "Place the ideas and supporting quotes on the concept map.",
    "Review sources and concept map for revisions or gaps.",
    "Identify conceptual connections among ideas from different sources.",
    "Group related ideas under an umbrella concept (macro-theme).",
    "Repeat to find the broadest macro-themes and check their coherence.",
    "Write the final macro-themes and formulate one super-theme.",
]


def load_modules(condition: Condition, prompt_dir: Path = PROMPT_DIR) -> dict[str, str]:
    """Study prompt modules in file order, then the app's additions."""
    files = sorted((prompt_dir / condition).glob("*.md")) + sorted((prompt_dir / "rag_additions").glob("*.md"))
    return {f.stem: f.read_text(encoding="utf-8").strip() for f in files}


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
            "user": self.message,
            "assistant": self.reply,
            "moves": [m.label for m in self.parsed.moves] if self.parsed.annotated else None,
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
    history: list[dict] = field(default_factory=list)
    concept_map: ConceptMap = field(default_factory=ConceptMap)
    log: list[dict] = field(default_factory=list)


class DialogicTutor:
    def __init__(self, llm: ChatLLM, retriever: Retriever, settings: Settings | None = None,
                 condition: Condition = "minimalist", prompt_dir: Path = PROMPT_DIR,
                 history_window: int = 20) -> None:
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown condition {condition!r}; use one of {list(CONDITIONS)}")
        self.llm = llm
        self.retriever = retriever
        self.settings = settings or Settings()
        self.condition = condition
        self.annotated = condition == "minimalist"  # only Minimalist's prompt asks for move annotations
        self.history_window = history_window
        self.modules = load_modules(condition, prompt_dir)

    def build_system_prompt(self, state: TutorState, retrieval: Retrieval) -> str:
        passages = "\n".join(
            f"[P{n}] ({h.chunk.source}, p. {h.chunk.page}) {h.chunk.text}"
            for n, h in enumerate(retrieval.hits, start=1)
        ) or "(no sources loaded)"
        state_block = "\n".join([
            "#STATE (updated every turn by the app)",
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
        last_reply = next((m["content"] for m in reversed(state.history) if m["role"] == "assistant"), "")
        context = parse_turn(last_reply, None, self.annotated).text
        retrieval = self.retriever.retrieve(message, context=context)
        system = self.build_system_prompt(state, retrieval)
        recent = state.history[-self.history_window:]
        raw = self.llm.complete(system, [*recent, {"role": "user", "content": message}])

        parsed = parse_turn(raw, self.settings.max_moves if self.annotated else None, self.annotated)
        step_before = state.step
        if parsed.next_step and 1 <= parsed.next_step <= len(TASK_STEPS):
            state.step = parsed.next_step
        leaks = find_leakage(parsed.text, [h.chunk.text for h in retrieval.hits])

        state.history += [{"role": "user", "content": message}, {"role": "assistant", "content": parsed.raw}]
        turn = TutorTurn(message, parsed, retrieval, step_before, state.step, leaks,
                         time.perf_counter() - started)
        state.log.append(turn.to_log())
        return turn
