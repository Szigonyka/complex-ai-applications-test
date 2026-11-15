"""PokéGraphRAG: hibrid (vektor + gráf) RAG Pokédex-adatokon.

Moduláris felépítés (mindegyik külön tesztelhető, a FastAPI-tól függetlenül):

- ``data``       PokéAPI CSV -> strukturált Pokédex (1-3. generáció)
- ``models``     Entity / Fact adatmodellek
- ``chunking``   Pokédex-kártya, mozgáslista és lore chunkok
- ``embed``      Embedder-ek (Gemini, tesztekhez hash-alapú)
- ``store``      Gráf-tárolók (Neo4j és memóriabeli, azonos interfésszel)
- ``entities``   Entitás-összekötés a kérdésben (HU + EN)
- ``retrieval``  vektoros keresés, gráfbejárás, RRF-fúzió
- ``pipeline``   Kérdés -> bizonyíték -> hivatkozásos válasz
- ``evalset``    Kérdéskészlet + gold válaszok közvetlenül a forrásadatból
- ``evaluate``   Módok összehasonlítása (CLI: python -m src.backend.pokegraph.evaluate)
- ``router``     FastAPI-végpontok (/pokegraph/...)
"""
