"""Streamlit interface: concept map workspace on the left, dialogic assistant on the right.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st

from minimalist_rag.concept_map import Theme
from minimalist_rag.config import Settings
from minimalist_rag.engine import build_session, load_samples
from minimalist_rag.evidence import check_quote
from minimalist_rag.ingest import load_document
from minimalist_rag.moves import parse_turn
from minimalist_rag.tutor import TASK_STEPS, TutorState

st.set_page_config(page_title="Minimalist-RAG", layout="wide")
BADGE = {"verbatim": "✅", "close": "🟡", "not_found": "❌"}


def new_session(api_key: str, condition: str) -> None:
    session = build_session(Settings(), api_key or None, condition)  # type: ignore[arg-type]
    state = TutorState()
    st.session_state.update(session=session, state=state, last_turn=None,
                            config=(api_key, condition))


# ---------------- Sidebar: setup and sources ----------------
with st.sidebar:
    st.header("Minimalist-RAG")
    api_key = st.text_input("OpenAI API key", type="password",
                            help="Leave empty to run in offline demo mode (template replies).")
    condition = st.radio("Assistant condition", ["minimalist", "baseline"],
                         help="Baseline removes the Discourse Architecture module, as in the thesis studies.")
    if "session" not in st.session_state or st.session_state.config != (api_key, condition):
        new_session(api_key, condition)
    session, state = st.session_state.session, st.session_state.state

    st.caption("🟢 GPT model connected" if session.online else "⚪ Offline demo mode (no API key)")
    st.subheader("Sources")
    uploads = st.file_uploader("Add PDF, TXT or MD files", type=["pdf", "txt", "md"], accept_multiple_files=True)
    for upload in uploads or []:
        name = Path(upload.name).stem
        if name not in session.store.documents:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / upload.name
                path.write_bytes(upload.getvalue())
                try:
                    doc = load_document(path, name=name)
                    n = session.store.add_document(doc, session.tutor.settings.chunk_size,
                                                   session.tutor.settings.chunk_overlap)
                    st.toast(f"Indexed {name}: {len(doc.pages)} pages, {n} chunks")
                except ValueError as err:
                    st.error(str(err))
    if st.button("Load sample sources", use_container_width=True):
        load_samples(session)
    for name in session.store.sources:
        st.write(f"• {name} ({len(session.store.documents[name].pages)} pp.)")

    st.subheader("Session")
    show_moves = st.toggle("Show discourse moves",
                           help="Research view: the move annotation behind each part of a turn (Minimalist only).")
    st.download_button("Download session log (JSON)", use_container_width=True,
                       data=json.dumps({"condition": condition, "final_step": state.step,
                                        "concept_map": state.concept_map.to_dict(), "turns": state.log},
                                       indent=2, default=str),
                       file_name="minimalist_session.json", mime="application/json")
    if st.button("Restart session", use_container_width=True):
        new_session(api_key, condition)
        st.rerun()

st.progress(state.step / len(TASK_STEPS), text=f"Step {state.step} of {len(TASK_STEPS)}: {TASK_STEPS[state.step - 1]}")
map_col, chat_col = st.columns([3, 2], gap="large")

# ---------------- Concept map ----------------
with map_col:
    st.subheader("Concept map")
    cmap = state.concept_map
    sel, org, con = st.tabs(["Selecting", "Organising", "Constructing"])

    with sel:
        with st.form("add_idea", clear_on_submit=True):
            idea = st.text_input("Idea box", help="The main idea, in your own words")
            quote = st.text_area("Quote box", height=80, help="The supporting quote, copied from the source")
            source = st.selectbox("Source", session.store.sources or ["(load a source first)"])
            if st.form_submit_button("Add to map") and idea and quote and session.store.sources:
                result = check_quote(quote, session.store.documents, source)
                cmap.add_idea(idea, quote, source, result)
        for item in cmap.ideas:
            ev = item.evidence
            with st.container(border=True):
                st.markdown(f"**#{item.id} {item.idea}**  \n_{item.source}_")
                st.markdown(f"> {item.quote}")
                if ev:
                    st.caption(f"{BADGE[ev.status]} {ev.label}")
                if st.button("Remove", key=f"rm{item.id}"):
                    cmap.remove_idea(item.id)
                    st.rerun()

    with org:
        if not cmap.ideas:
            st.info("Add ideas in the Selecting column first.")
        with st.form("add_theme", clear_on_submit=True):
            theme = st.text_input("Macro theme (umbrella term)")
            members = st.multiselect("Ideas under this theme", [i.id for i in cmap.ideas],
                                     format_func=lambda n: f"#{n} {next(i.idea for i in cmap.ideas if i.id == n)}")
            if st.form_submit_button("Add theme") and theme:
                cmap.themes.append(Theme(theme.strip(), list(members)))
        for t in cmap.themes:
            st.markdown(f"**{t.name}**: " + (", ".join(f"#{n}" for n in t.idea_ids) or "no ideas yet"))

    with con:
        cmap.super_proposition = st.text_area("Super proposition: the overarching argument across your sources",
                                              value=cmap.super_proposition, height=140)

# ---------------- Chat ----------------
with chat_col:
    st.subheader("Assistant")
    chat = st.container(height=560)
    with chat:
        if not state.history:
            st.caption("Say hello to the assistant to begin.")
        for msg in state.history:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant" and not show_moves:
                    st.markdown(parse_turn(msg["content"], None, session.tutor.annotated).text)
                else:
                    st.markdown(msg["content"].replace("\n", "  \n"))

    if prompt := st.chat_input("Reply to the assistant"):
        with st.spinner("Thinking..."):
            st.session_state.last_turn = session.tutor.respond(prompt, state)
        st.rerun()

    turn = st.session_state.last_turn
    if turn:
        with st.expander("Passages the assistant consulted for its last turn"):
            if turn.retrieval.off_topic:
                st.warning("This message looked unrelated to your sources, so the assistant redirected you to the task.")
            for h in turn.retrieval.hits:
                st.markdown(f"**{h.chunk.source}, p. {h.chunk.page}** (relevance {h.score:.2f})  \n{h.chunk.text}")
