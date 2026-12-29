import re
import uuid

import requests
import streamlit as st
from streamlit_agraph import Config, Edge, Node, agraph

API_URL = "http://127.0.0.1:8000/pokegraph/chat"
MODES = ["hybrid", "graph", "vector", "naive"]


def ask(question, mode):
    response = requests.post(
        API_URL,
        json={
            "session_id": st.session_state.poke_session,
            "question": question,
            "mode": mode,
        },
        timeout=200,
    )
    response.raise_for_status()
    return response.json()


def show_graph(facts):
    names = set()
    edges = []
    for fact in facts:
        match = re.match(r"(.+) -([A-Z_]+)-> (.+)", fact)
        if match:
            source, relation, target = match.groups()
            names.update([source, target])
            edges.append(
                Edge(
                    source=source,
                    target=target,
                    label=relation,
                    length=200,
                    font={"color": "#9aa0a6", "size": 10, "strokeWidth": 0},
                )
            )
    nodes = []
    for name in sorted(names):
        nodes.append(Node(id=name, label=name, size=15, font={"color": "#9aa0a6"}))
    agraph(nodes, edges, Config(width=700, height=500, directed=True, physics=True))


def show_sources(result):
    if not result["chunks"] and not result["facts"]:
        return
    with st.expander("Források"):
        for number, chunk in enumerate(result["chunks"], start=1):
            st.markdown(f"**[C{number}]** {chunk['text']}")
        for number, fact in enumerate(result["facts"], start=1):
            st.markdown(f"**[G{number}]** `{fact}`")

def render():
    st.header("PokéGraphRAG")
    st.caption(
        "Pokédex-asszisztens az első 386 pokémonhoz. Szövegből és tudásgráfból "
        "keres, és minden válaszhoz megmutatja a forrásait."
    )
    if "poke_session" not in st.session_state:
        st.session_state.poke_session = str(uuid.uuid4())
        st.session_state.poke_messages = []

    mode = st.selectbox("Keresési mód", MODES, key="poke_mode")

    for question, result in st.session_state.poke_messages:
        st.chat_message("user").write(question)
        with st.chat_message("assistant"):
            st.write(result["answer"])
            show_sources(result)

    if st.session_state.poke_messages:
        facts = st.session_state.poke_messages[-1][1]["facts"]
        if facts:
            st.subheader("Az utolsó válasz gráfja")
            show_graph(facts)

    question = st.chat_input("Kérdezz a pokémonokról!", key="poke_input")
    if question:
        try:
            with st.spinner("Keresés és válaszadás..."):
                result = ask(question, mode)
        except requests.RequestException as error:
            st.error(f"Nem sikerült a kérés: {error}")
            return
        st.session_state.poke_messages.append((question, result))
        st.rerun()