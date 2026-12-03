"""Dialogic compliance evaluation: replay scripted students against both conditions.

For each assistant turn it checks rules shared by both study prompts (ends with an
open question, non-evaluative acknowledgement, no copying from sources) and, for
Minimalist only, its annotations and Move Rules. Results go to eval/results/.

    python eval/run_dialogue.py             # needs OPENAI_API_KEY
    python eval/run_dialogue.py --offline   # pipeline smoke test with template replies
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minimalist_rag.config import Settings
from minimalist_rag.engine import build_session, load_samples
from minimalist_rag.llm import OfflineLLM
from minimalist_rag.metrics import has_follow_up, turn_compliance
from minimalist_rag.tutor import TutorState

SCRIPTS = Path(__file__).with_name("student_scripts.json")
RESULTS = Path(__file__).with_name("results")


def run(condition: str, offline: bool) -> dict:
    rows, move_counts = [], Counter()
    for script in json.loads(SCRIPTS.read_text())["scripts"]:
        session = build_session(Settings(), condition=condition, llm=OfflineLLM() if offline else None)
        if not offline and not session.online:
            raise SystemExit("Set OPENAI_API_KEY, or use --offline for a smoke test")
        load_samples(session)
        state = TutorState()
        for message in script["turns"]:
            turn = session.tutor.respond(message, state)
            check = turn_compliance(turn.parsed, turn.leaks)
            if turn.parsed.annotated:
                move_counts.update(m.label for m in turn.parsed.moves)
            rows.append({"script": script["name"], "user": message, "assistant": turn.reply,
                         "moves": turn.to_log()["moves"], "off_topic": turn.retrieval.off_topic,
                         "step": turn.step_after, "words": len(turn.reply.split()), **vars(check),
                         "has_follow_up": has_follow_up(turn.parsed), "all_pass": check.all_pass})
    rules = ["ends_with_question", "open_question", "non_evaluative", "no_source_leakage",
             "annotated_correctly", "follows_move_rules", "has_follow_up", "all_pass"]
    summary = {}
    for rule in rules:
        values = [r[rule] for r in rows if r[rule] is not None]
        summary[rule] = round(sum(values) / len(values), 3) if values else None
    summary["mean_words_per_turn"] = round(sum(r["words"] for r in rows) / len(rows), 1)
    return {"condition": condition, "turns": len(rows), "summary": summary, "move_counts": dict(move_counts), "turns_detail": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    print(f"{'rule':<22}{'minimalist':>12}{'baseline':>12}")
    results = {c: run(c, args.offline) for c in ("minimalist", "baseline")}
    def fmt(value, rule):
        if value is None:
            return "n/a"
        return f"{value:.1f}" if rule == "mean_words_per_turn" else f"{value:.0%}"

    for rule in results["minimalist"]["summary"]:
        m, b = results["minimalist"]["summary"][rule], results["baseline"]["summary"][rule]
        print(f"{rule:<22}{fmt(m, rule):>12}{fmt(b, rule):>12}")
    out = RESULTS / f"dialogue-{'offline' if args.offline else 'gpt'}-{stamp}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nFull transcripts and per-turn checks: {out}")
