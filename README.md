![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google%20Gemini-8E75B2?style=flat&logo=googlegemini&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-FC5E20?style=flat)
![MongoDB](https://img.shields.io/badge/MongoDB-4EA94B?style=flat&logo=mongodb&logoColor=white)
![Neo4j](https://img.shields.io/badge/Neo4j-018bff?style=flat&logo=neo4j&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?style=flat&logo=Prometheus&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=flat&logo=pydantic&logoColor=white)

# Komplex MI alkalmazások fejlesztése

A projekt célja, hogy a hagyományos "Jupyter Notebook" szintű kísérletezésen túllépve, egy valós, skálázható szoftverarchitektúrát hozzunk létre, amely egy FastAPI backendből, egy Streamlit frontendből, valamint több adatbázisból áll.

---

##  RAG és a "Memória"

A modern Nagy Nyelvi Modellek (LLM-ek, mint a Gemini) lenyűgözőek, de van két komoly kihívás velük kapcsolatban:
1. **Nincs friss/privát tudásuk:** Nem látnak bele a vállalatod belső dokumentumaiba.
2. **"Amnéziásak":** Minden HTTP kérést tiszta lappal kezdenek, nem emlékszenek az egy perccel ezelőtt feltett kérdésedre.

Ezt a két problémát oldjuk meg az architektúránkkal:

### 1. RAG (Retrieval-Augmented Generation) és Vektorok
A saját dokumentumainkat vektorokká (számsorozatokká) alakítjuk az **Embedding** technológia segítségével, és egy **ChromaDB vektoradatbázisban** tároljuk. Amikor a felhasználó kérdez, a rendszer megkeresi a leginkább releváns bekezdéseket a térben, és ezt "puskaként" átadja a modellnek.

### 2. Állapottartó (Stateful) Beszélgetés és NoSQL
Ahhoz, hogy a gép emlékezzen a beszélgetés fonalára, bevezettünk egy **MongoDB (NoSQL) adatbázist**. 
* **Miért NoSQL?** Az MI-vel folytatott beszélgetések (kiküldött promptok, kapott válaszok, metaadatok) természetes módon JSON/dokumentum formátumúak, amire a MongoDB tökéletes választás. A relációs adatbázisok (SQL) ehhez túl merevek lennének.
* A rendszer generál egy `session_id`-t, és minden üzenetváltást letárol, így a következő kérdésnél a FastAPI a teljes beszélgetési előzményt fel tudja tölteni a modell memóriájába.

---

## Technológiai Stack és Architektúra

A projekt a legmodernebb ipari standardokra (Docker Compose) épül:
* **Környezet:** Docker DevContainer (Python App + MongoDB konténerek közös hálózaton).
* **Backend:** `FastAPI` (Aszinkron API), `Motor` (Aszinkron MongoDB driver) és `Pillow` (Memórián belüli képkezelés).
* **Frontend:** `Streamlit` (Modern, Python-alapú chat UI).
* **Adatbázisok:** `ChromaDB` (vektoroknak) és `MongoDB` (munkameneteknek és chat logoknak).
* **MI Integráció:** Hivatalos `google-genai` SDK.

---

## Fejlesztői Környezet Indítása

### 1. Előfeltételek és Beállítások
Győződj meg róla, hogy a VS Code-ban a DevContainer felépült (a Docker Compose alapján). 
Létre kell hoznod egy `.env` nevű fájlt a projekt gyökerében:
```env
GEMINI_API_KEY=ide_masold_a_sajat_kulcsod
```

## 2. Csatlakozás a MongoDB-hez (VS Code Plugin)
Nem kell vaktában kódolnod! A DevContainer tartalmaz egy hivatalos MongoDB kiterjesztést.

Kattints a VS Code bal oldali sávjában a MongoDB (falevél) ikonra.

Kattints az Add Connection gombra.

A fenti parancssorba írd be: mongodb://mongo:27017 majd nyomj Entert.
> (Megjegyzés: A Docker belső hálózata miatt a host nevünk mongo, nem pedig localhost!)

## 3. A Szolgáltatások Futtatása (Makefile)
A backendet és a frontendet két külön terminálablakban kell futtatnod!

A Backend API indítása:
Nyiss egy terminált, és add ki az alábbi parancsot (indul a `http://localhost:8000` címen).
```bash
make run-api
```

UI indítása:
Nyiss egy ÚJ terminálablakot (a + ikonnal), és indítsd el a felhasználói felületet:

```bash
make run-app
```

> Ez automatikusan megnyitja a böngészőben a Streamlit alkalmazást (jellemzően a http://localhost:8501 címen).

### 3. Multimodális Gépi Látás (Vision)
A rendszer képes képeket (számlákat, diagramokat, vizuális adatokat) fogadni és feldolgozni a Gemini 3.5 Flash modell segítségével, ami közvetlenül strukturált adatokat vagy elemzést generál a bináris fájlokból.

###  Az Adatfolyam Vizualizációja (Multimodális Látvány)
Az alábbi ábra bemutatja, hogyan utazik egy képes-szöveges kérés a kliensgéptől egészen az MI szerveréig és vissza:

```mermaid
sequenceDiagram
    actor User as Felhasználó (Streamlit)
    participant API as FastAPI Backend
    participant Mongo as MongoDB
    participant Gemini as Google Gemini API

    User->>API: 1. POST /chat_with_image (Kép bytes + Kérdés text)
    activate API
    API->>API: 2. Kép memóriába konvertálása (PIL / io.BytesIO)
    API->>Gemini: 3. generate_content([Kép, Kérdés])
    activate Gemini
    Gemini-->>API: 4. Elemzés / Válasz visszatérése
    deactivate Gemini
    API->>Mongo: 5. Kérés és Válasz aszinkron mentése (Chat History)
    Mongo-->>API: Sikeres mentés (Ack)
    API-->>User: 6. JSON válasz (Szöveg + Képfájl metaadat)
    deactivate API
    User->>User: 7. Frontend frissíti a UI-t (Új üzenet a chaten)
```
### 4. Tudásgráfok és GraphRAG (Neo4j)
A vektorok jók a szemantikai hasonlóság keresésére, de a pontos relációk (pl. "Ki kinek a felettese?") megtalálásához hálózatokra van szükség. A bemeneti szövegekből az MI entitás-kapcsolat hármasokat (Triples) nyer ki, amelyeket egy **Neo4j gráfadatbázisban** tárolunk, a felületen pedig a `streamlit-agraph` segítségével vizuálisan, interaktívan is megjelenítünk.

```mermaid
graph LR
    A[Nyers Szöveg] -->|API Kérés| B(Gemini 3.5 Flash)
    B -->|Entitás Kinyerés| C{JSON Triples}
    C -->|Relációk| D[(Neo4j Gráfadatbázis)]
    C -->|Vizuális Render| E[Streamlit UI - Agraph]
```

## Project struktúra

```
/
├── .devcontainer/
│   ├── devcontainer.json
│   └── docker-compose.yml    # Itt van definiálva a Python és a MongoDB konténer
├── src/
│   ├── backend/          
│   │   └── api.py            # FastAPI végpontok (RAG és Chat logika)
│   └── frontend/
│       └── app.py            # Streamlit UI (Feltöltés és Chat felület)
├── chroma_db/                # Lokális vektoradatbázis (automatikusan létrejön)
├── requirements.txt          # Függőségek (FastAPI, Streamlit, motor, chromadb, stb.)
├── Makefile                  # Egyszerűsített parancsok futtatáshoz
└── .env                      # API kulcsok (NE KÜLDD BE GITHUB-RA!)
```
---

## ⚠️ Ismert jelenségek (Hibatűrés)

Mivel az alkalmazás élő felhőszolgáltatásokra (Google Gemini API) támaszkodik, előfordulhatnak terhelési tüskék a szervereiken. 
* Ha a felületen `503 UNAVAILABLE` (Leterheltség) hibát kapsz: a Google szerverei ideiglenesen túlterheltek. Várj pár másodpercet és próbáld újra elküldeni az üzenetet.
* Ha a feltöltött képnél a Streamlit figyelmeztetést dob, ellenőrizd, hogy a kiterjesztés szabványos `jpg`, `jpeg` vagy `png` formátumú-e, és mérete nem haladja meg a 20MB-ot.

---

## 7. PokéGraphRAG – hibrid (vektor + gráf) RAG Pokédex-adatokon

Egyetlen, fókuszált alrendszer a 02-es (vektoros RAG) és az 05-ös (Neo4j gráf) ág összekötésére.
Az alap kódban a gráf csak feltöltődik, a válaszadás során soha nem kérdezi le senki; itt a gráf
valódi retrieval-forrás lesz, és mérhető, hogy mikor segít a sima vektoros kereséshez képest.

```mermaid
flowchart LR
    Q[Kérdés] --> V[Vektoros keresés<br/>ChromaDB, top-k chunk]
    Q --> E[Entitás-összekötés<br/>Pokémon / típus / mozgás / képesség]
    E --> G[Gráfbejárás Neo4j<br/>1-3 ugrás + metszet]
    V --> F[RRF-fúzió]
    G --> F
    G --> T[Gráf-tények]
    F --> P[Prompt: számozott források]
    T --> P
    P --> A[Gemini: hivatkozásos válasz<br/>vagy 'nincs elég információ']
```

**Négy mód ugyanazon az adaton (ablációhoz):** `naive` (az alap RAG: top-2), `vector`
(chunkolt, top-k), `graph` (csak gráf), `hybrid` (vektor + gráf, RRF).

**Adat:** [PokéAPI](https://pokeapi.co/docs/v2) CSV-k, 1-3. generáció (386 Pokémon). A letöltő
szkript a PokéAPI GitHub-repójából szedi a statikus fájlokat (nem az élő API-t terheli), egyszer.

### Futtatás

```bash
pip install -r requirements.txt            # a meglévő csomagok elegendők
make pokedata                              # PokéAPI CSV-k letöltése ( -> data/pokeapi, ~20 MB )
make run-api                               # 1. terminál
make run-app                               # 2. terminál
```

A UI **🔴 PokéGraphRAG** tabján: *Adatok betöltése* (gráf a Neo4j-be, chunkok a ChromaDB-be;
idempotens, újrafuttatáskor csak a hiányzó chunkokat embedeli), majd kérdezz, vagy az
*Összehasonlítás mind a 4 módban* gombbal nézd meg ugyanazt a kérdést négy módban. Példák:

- Milyen típusú az a Pokémon, amiből Charmeleon fejlődik ki? *(2 ugrás)*
- Mi Charmander végső fejlődési alakja, és milyen típusú az? *(3 ugrás)*
- Mely Fire típusú Pokémonok tanulják meg a(z) Ember mozgást szintlépéssel? *(metszet)*

### Kiértékelés

```bash
make test        # 26 offline teszt (nem kell hozzá API-kulcs, Neo4j vagy hálózat)
make eval        # kérdéskészlet x 4 mód, eredmény: eval_results/*.json|md|csv
python -m src.backend.pokegraph.evaluate --per-category 10 --store neo4j --sleep 4
```

A gold válaszok közvetlenül a forrás-CSV-ből számolódnak (nem a gráfból), kézi címkézés nélkül.
Kategóriák: `type1` (1 ugrás), `pre_type`, `weak_to` (2 ugrás), `final_form` (3 ugrás),
`intersect_move`, `intersect_ability` (két feltétel metszete). Mérőszámok módonként és
kategóriánként: válasz-precision/recall/F1, *evidence recall* (a gold nevek benne vannak-e a
lekért bizonyítékban, az LLM-től függetlenül), elutasítási arány, késleltetés.

### Felépítés (`src/backend/pokegraph/`)

| Fájl | Szerep |
|---|---|
| `data.py` | PokéAPI CSV -> strukturált Pokédex |
| `chunking.py` | Pokédex-kártya, mozgáslista és lore chunkok (mondathatáron, átfedéssel) |
| `store.py` | gráf-tároló: Neo4j (paraméterezett Cypher) és memóriabeli, azonos interfésszel |
| `entities.py` | entitás-összekötés a kérdésben (EN + HU típusnevek) |
| `retrieval.py` | vektoros keresés, gráfbejárás (ugrásonként korlátozva), RRF |
| `pipeline.py` | bizonyíték -> hivatkozásos válasz, elutasítás, retry, Prometheus-metrika |
| `evalset.py`, `evaluate.py` | gold kérdéskészlet, pontozás, CLI |
| `router.py` | `/pokegraph/{ingest,stats,ask,compare}` végpontok |

Az eredeti fájlokban csak minimális a változás: 2 sor az `api.py`-ban (router), 1 tab az `app.py`-ban.
A Pokémon-csomópontok külön címkéket kapnak (`Pokemon`, `PokeType`, `PokeMove`, `PokeAbility`),
így nem keverednek a kurzus általános gráfjával.

### Ismert korlátok

- A kérdéskészlet sablonos és angol entitásneveket használ, ezért a gráf-retrieval itt kedvezőbben
  szerepel, mint szabad szöveges kérdéseknél. Érdemes kézzel írt, természetes kérdésekkel
  kiegészíteni.
- Az entitás-összekötés szabályalapú: a magyar ragozott típusneveket csak részben ismeri
  (pl. *tűz-típusú*, *vízzel* igen; *tűzben* nem). Mozgásnak/képességnek csak a szintlépéssel
  tanultak vannak a gráfban (a TM/HM mozgások, pl. Surf, nem).
- A tesztek a memóriabeli tárolót és hash-embeddert használják; a Neo4j-s ág és a Gemini-hívások
  a saját környezetedben futtatandók (lásd fent).
