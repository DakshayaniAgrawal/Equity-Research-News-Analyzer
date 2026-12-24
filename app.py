import os
from pathlib import Path
import streamlit as st
from engine import Index, parse

st.set_page_config(page_title="Equity Research | News desk", layout="wide")
st.caption("EQUITY RESEARCH   /   NEWS DESK")
st.title("What moved the numbers?")
st.write("Search company updates and inspect the evidence behind each answer.")
with st.sidebar:
    st.header("Research library")
    file = st.file_uploader("Articles · CSV", type=["csv"])
    cloud = st.toggle("OpenAI + FAISS")
    if cloud:
        st.warning("Indexing sends article content to OpenAI. Questions and selected passages are also sent. API charges may apply.")
        key = os.getenv("OPENAI_API_KEY") or st.text_input("OpenAI API key", type="password")
        if not key:
            st.stop()
    else:
        key = None
        st.caption("Local keyword search · no API key required")
    raw = file.getvalue() if file else Path("demo.csv").read_bytes()
    if not file:
        st.info("Fictional demo data · all figures are simulated.")
    try:
        rows = parse(raw)
    except (ValueError, UnicodeError) as error:
        st.error(str(error))
        st.stop()
    st.metric("Unique articles", len(rows))
    state = st.session_state
    if state.get("config") != (raw, key):
        state.config = (raw, key)
        state.index = None
    if st.button("Build index", type="primary") or (not cloud and state.index is None):
        try:
            with st.spinner("Indexing articles…"):
                state.index = Index(rows, key)
        except Exception:
            st.error("Indexing failed. Check API access, quota, and dependencies.")
if state.index is None:
    st.info("Choose Build index in the sidebar to begin.")
    st.stop()
with st.form("ask"):
    q = st.text_input("Research question", placeholder="How did Aster Motors explain Q3 revenue growth?", max_chars=600)
    submit = st.form_submit_button("Search articles", type="primary")
if submit and q.strip():
    try:
        hits = state.index.search(q)
    except Exception:
        st.error("Search failed. Check API access and retry.")
        st.stop()
    if cloud and hits:
        try:
            st.subheader("Research brief")
            st.write(state.index.answer(q, hits))
            st.caption("Verify each claim against the excerpts below.")
        except Exception:
            st.warning("Generation failed. Retrieved passages are available below.")
    st.subheader("Source excerpts")
    if not hits:
        st.info("No matching terms. Try a company or metric.")
    for i, row in enumerate(hits, 1):
        with st.container(border=True):
            st.text(f"[{i}] {row['title']}")
            st.caption(" · ".join(filter(None, [row["date"], row["source"]])))
            st.text(row["text"])
