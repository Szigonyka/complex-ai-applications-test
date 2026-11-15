"""A 6. tab (PokéGraphRAG) felülete. Az app.py csak a ``render`` függvényt hívja."""

import requests
import streamlit as st
from streamlit_agraph import Config, Edge, Node, agraph

KIND_COLOR = {
    "pokemon": "#e63946",
    "type": "#457b9d",
    "move": "#2a9d8f",
    "ability": "#e9c46a",
}
MODES = {
    "hybrid": "Hibrid (vektor + gráf)",
    "vector": "Vektoros RAG (chunkolt)",
    "graph": "Csak gráf",
    "naive": "Naiv RAG (top-2, mint az alap)",
}
EXAMPLES = [
    "Milyen típusú az a Pokémon, amiből Charmeleon fejlődik ki?",
    "Mi Charmander végső fejlődési alakja, és milyen típusú az?",
    "Mely típusú támadások hatásosak (legalább kétszeres sebzés) Charmander ellen?",
    "Mely Fire típusú Pokémonok tanulják meg a(z) Ember mozgást szintlépéssel az 1-3. generációban?",
    "Mely Electric típusú Pokémonok rendelkezhetnek a(z) Static képességgel?",
]


def _post(api: str, path: str, payload: dict, timeout: int = 180):
    response = requests.post(f"{api}{path}", json=payload, timeout=timeout)
    if response.status_code != 200:
        raise RuntimeError(
            response.json().get("detail", response.text)
            if response.headers.get("content-type", "").startswith("application/json")
            else response.text
        )
    return response.json()


def _draw_graph(edges: list[dict], key: str):
    if not edges:
        st.caption("Ebben a módban nincs gráf-bizonyíték.")
        return
    nodes, seen = [], set()
    for e in edges:
        for side in ("source", "target"):
            nid = f"{e[side + '_kind']}:{e[side]}"
            if nid not in seen:
                seen.add(nid)
                nodes.append(
                    Node(
                        id=nid,
                        label=e[side],
                        size=18,
                        color=KIND_COLOR.get(e[side + "_kind"], "#999"),
                    )
                )
    links = [
        Edge(
            source=f"{e['source_kind']}:{e['source']}",
            target=f"{e['target_kind']}:{e['target']}",
            label=e["rel"].replace("_", " ").lower(),
        )
        for e in edges
    ]
    config = Config(
        width=700,
        height=450,
        directed=True,
        physics=True,
        hierarchical=False,
        link={"labelProperty": "label", "renderLabel": True},
    )
    agraph(nodes=nodes, edges=links, config=config)


def _show_result(result: dict, key: str):
    if result["refused"]:
        st.warning(result["answer"])
    else:
        st.markdown(result["answer"])
    t = result["timings"]
    st.caption(
        f"Mód: **{result['mode']}** · retrieval {t['retrieval']} s · generálás "
        f"{t['generation']} s · horgonyok: "
        + (", ".join(f"{a['name']} ({a['kind']})" for a in result["anchors"]) or "–")
    )
    ev = result["evidence"]
    with st.expander(f"📄 Szövegrészletek ({len(ev['chunks'])})"):
        for i, c in enumerate(ev["chunks"], start=1):
            dist = (
                f" · távolság {c['distance']:.3f}"
                if c.get("distance") is not None
                else ""
            )
            st.markdown(f"**[C{i}]** `{c['id']}` ({c['source']}{dist})")
            st.write(c["text"])
    with st.expander(f"🕸️ Gráf-tények ({len(ev['facts']) + len(ev['lines'])})"):
        for line in ev["lines"]:
            st.write("• " + line)
        st.code("\n".join(ev["facts"]) or "–")
    if result.get("edges"):
        with st.expander("🔎 Bejárt részgráf"):
            _draw_graph(result["edges"], key)


def render(api: str):
    st.header("🔴 PokéGraphRAG")
    st.caption(
        "Hibrid RAG: vektoros keresés (ChromaDB) + tudásgráf-bejárás (Neo4j), "
        "hivatkozásos válasszal. Adat: PokéAPI, 1-3. generáció."
    )

    with st.expander("⚙️ Adatok betöltése (egyszer kell)"):
        scope = st.select_slider(
            "Hatókör",
            options=[151, 251, 386],
            value=386,
            format_func=lambda n: f"{n} Pokémon",
        )
        reset = st.checkbox("Meglévő PokéGraph törlése betöltés előtt")
        if st.button("Betöltés (gráf + vektorok)"):
            with st.spinner("Gráf felépítése és embedding... (néhány perc is lehet)"):
                try:
                    st.json(
                        _post(
                            api,
                            "/pokegraph/ingest",
                            {"max_species": scope, "reset_graph": reset},
                            timeout=1800,
                        )
                    )
                except Exception as exc:
                    st.error(f"❌ {exc}")
        if st.button("Állapot"):
            try:
                st.json(requests.get(f"{api}/pokegraph/stats", timeout=30).json())
            except Exception as exc:
                st.error(f"❌ {exc}")

    example = st.selectbox("Példakérdések", ["(saját kérdés)"] + EXAMPLES)
    question = st.text_input(
        "Kérdés",
        value=example if example != "(saját kérdés)" else "",
        key=f"pg_q_{example}",
        placeholder="pl. Milyen típusú az a Pokémon, amiből Charmeleon fejlődik ki?",
    )
    col1, col2, col3 = st.columns(3)
    mode = col1.selectbox("Mód", list(MODES), format_func=MODES.get)
    k = col2.slider("Szövegrészletek (k)", 1, 20, 8)
    hops = col3.slider("Gráf-ugrások", 1, 4, 3)

    ask_col, cmp_col = st.columns(2)
    if ask_col.button("Kérdezz", type="primary") and question.strip():
        with st.spinner("Keresés és válaszgenerálás..."):
            try:
                st.session_state["pg_single"] = _post(
                    api,
                    "/pokegraph/ask",
                    {"question": question, "mode": mode, "k": k, "hops": hops},
                )
                st.session_state.pop("pg_compare", None)
            except Exception as exc:
                st.error(f"❌ {exc}")
    if cmp_col.button("Összehasonlítás mind a 4 módban") and question.strip():
        with st.spinner("4 mód futtatása..."):
            try:
                st.session_state["pg_compare"] = _post(
                    api,
                    "/pokegraph/compare",
                    {"question": question, "k": k, "hops": hops},
                    timeout=600,
                )
                st.session_state.pop("pg_single", None)
            except Exception as exc:
                st.error(f"❌ {exc}")

    if "pg_single" in st.session_state:
        _show_result(st.session_state["pg_single"], "single")
    if "pg_compare" in st.session_state:
        results = st.session_state["pg_compare"]["results"]
        tabs = st.tabs([MODES[r["mode"]] for r in results])
        for tab, result in zip(tabs, results):
            with tab:
                _show_result(result, result["mode"])
