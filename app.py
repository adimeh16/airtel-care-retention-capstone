import json
from pathlib import Path

import pandas as pd
import streamlit as st

from guards import guard
from rag import (
    build_chunk_store,
    embed_chunks,
    rank_chunks,
    answer_question as rag_answer_question,
    FALLBACK,
    REFUSAL,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

@st.cache_resource
def load_care_resources():
    # Load the selected E2 configuration.
    with open(OUTPUTS / "rag_choice.json", "r", encoding="utf-8") as file:
        choice = json.load(file)

    # Build the same chunk store and embeddings used in Part E2.
    articles = pd.read_csv(DATA / "kb_articles.csv")

    chunk_store = build_chunk_store(articles)

    embeddings = {
        strategy: embed_chunks(chunks)
        for strategy, chunks in chunk_store.items()
    }

    return choice, chunk_store, embeddings

def get_care_answer(question, choice, chunk_store, embeddings):
    strategy = choice["strategy"]

    chunks = chunk_store[strategy]
    chunk_embeddings = embeddings[strategy]

    ranked = rank_chunks(
        question,
        chunks,
        chunk_embeddings
    )

    return rag_answer_question(
        question,
        ranked,
        choice["k"],
        choice["threshold"]
    )

def main():
    st.title("Airtel Care Desk")

    choice, chunk_store, embeddings = load_care_resources()

    if "history" not in st.session_state:
        st.session_state.history = []

    question = st.text_input(
        "Ask the care desk",
        key="question"
    )

    if st.button("Ask", key="ask"):
        decision = guard(question)

        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)

        else:
            answer = get_care_answer(
                question,
                choice,
                chunk_store,
                embeddings
            )

            if answer in (FALLBACK, REFUSAL):
                outcome = answer
                st.error(answer)
            else:
                outcome = answer
                st.success(answer)

        st.session_state.history.append({
            "question": question,
            "outcome": outcome
        })

    # Display question history in the sidebar.
    st.sidebar.markdown("## Question History")

    for item in st.session_state.history:
        st.sidebar.markdown(
            f"**Question:** {item['question']}"
        )
        st.sidebar.markdown(
            f"**Outcome:** {item['outcome']}"
        )
        st.sidebar.divider()


if __name__ == "__main__":
    main()