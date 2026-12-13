"""Part E4: the care console. Runs offline: streamlit run app.py
Every question goes through the input guard first; allowed questions are answered from the help-centre
articles with the retrieval configuration chosen in outputs/rag_choice.json.
"""
import json

import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import ChunkStore, answer


@st.cache_resource
def load_store():
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    store = ChunkStore(pd.read_csv("data/kb_articles.csv"), choice["strategy"])
    return store, choice


st.title("Airtel care desk assistant")
st.caption("Answers come only from the help-centre articles. Synthetic data, offline stand-in model.")

if "history" not in st.session_state:
    st.session_state.history = []

store, choice = load_store()
question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: %s" % decision)
        outcome = "blocked: %s" % decision
    else:
        reply = answer(store, question, choice["k"], choice["threshold"])
        if reply in (FALLBACK, REFUSAL):
            st.error(reply)
            outcome = "refused"
        else:
            st.success(reply)
            outcome = "answered"
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("### History")
for item in st.session_state.history:
    st.sidebar.markdown("**%s**  \n%s" % (item["question"] or "(empty)", item["outcome"]))
    st.sidebar.divider()
