"""Dialogic compliance evaluation: replay scripted students against both conditions.

For each tutor turn it checks the design rules (move limit, closing open question,
non-evaluative acknowledgement, no copying from sources, correct move tagging), plus
whether off-topic turns were flagged. Results go to eval/results/.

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
from minimalist_rag.metrics import turn_compliance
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
        session.tutor.start(state)
        for message in script["turns"]:
            turn = session.tutor.respond(message, state)
            check = turn_compliance(turn.parsed, turn.leaks, session.tutor.settings.max_moves)
            move_counts.update(m.tag for m in turn.parsed.moves)
            rows.append({"script": script["name"], "student": message, "tutor": turn.reply,
                         "moves": [m.tag for m in turn.parsed.moves], "off_topic": turn.retrieval.off_topic,
                         "step": turn.step_after, **vars(check), "all_pass": check.all_pass})
    n = len(rows)
    rules = ["within_move_limit", "ends_with_question", "open_question", "non_evaluative",
             "no_source_leakage", "tagged_correctly", "all_pass"]
    summary = {rule: round(sum(r[rule] for r in rows) / n, 3) for rule in rules}
    summary["follow_up_rate"] = round(sum("FOLLOW-UP" in r["moves"] for r in rows) / n, 3)
    return {"condition": condition, "turns": n, "summary": summary, "move_counts": dict(move_counts), "turns_detail": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    print(f"{'rule':<22}{'minimalist':>12}{'baseline':>12}")
    results = {c: run(c, args.offline) for c in ("minimalist", "baseline")}
    for rule in results["minimalist"]["summary"]:
        print(f"{rule:<22}{results['minimalist']['summary'][rule]:>12.0%}{results['baseline']['summary'][rule]:>12.0%}")
    out = RESULTS / f"dialogue-{'offline' if args.offline else 'gpt'}-{stamp}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nFull transcripts and per-turn checks: {out}")
