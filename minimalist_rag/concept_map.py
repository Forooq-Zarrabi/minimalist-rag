"""The researcher's concept map: Selecting, Organising and Constructing columns (thesis §7.2.2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .evidence import EvidenceResult


@dataclass
class Idea:
    id: int
    idea: str
    quote: str
    source: str
    evidence: EvidenceResult | None = None


@dataclass
class Theme:
    name: str
    idea_ids: list[int] = field(default_factory=list)


@dataclass
class ConceptMap:
    ideas: list[Idea] = field(default_factory=list)        # Selecting
    themes: list[Theme] = field(default_factory=list)      # Organising
    super_proposition: str = ""                            # Constructing

    def add_idea(self, idea: str, quote: str, source: str, evidence: EvidenceResult | None = None) -> Idea:
        new = Idea(id=max((i.id for i in self.ideas), default=0) + 1, idea=idea.strip(),
                   quote=quote.strip(), source=source, evidence=evidence)
        self.ideas.append(new)
        return new

    def remove_idea(self, idea_id: int) -> None:
        self.ideas = [i for i in self.ideas if i.id != idea_id]
        for theme in self.themes:
            theme.idea_ids = [i for i in theme.idea_ids if i != idea_id]

    def to_prompt(self) -> str:
        if not (self.ideas or self.themes or self.super_proposition):
            return "(empty)"
        lines = ["Selecting column (main ideas + supporting quotes):"]
        for i in self.ideas:
            status = i.evidence.status.upper().replace("_", " ") if i.evidence else "UNCHECKED"
            lines.append(f'  #{i.id} [{i.source}] {i.idea} | quote: "{i.quote}" | evidence: {status}')
        lines.append("Organising column (macro themes):")
        for t in self.themes:
            lines.append(f"  {t.name}: ideas {', '.join(f'#{n}' for n in t.idea_ids) or 'none yet'}")
        lines.append(f"Constructing column (super proposition): {self.super_proposition or '(not yet written)'}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return asdict(self)
