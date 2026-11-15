"""A módok (naive / vector / graph / hybrid) összehasonlítása a gold kérdéskészleten.

Futtatás a repó gyökeréből:

    python -m src.backend.pokegraph.evaluate --per-category 6 --store memory --sleep 4

Mérőszámok kérdéskategóriánként és módonként: válasz-precision/recall/F1 (a gold nevek a
forrás-CSV-ből jönnek), evidence-recall (a gold nevek benne vannak-e a lekért bizonyítékban -
ez a retrieval minősége az LLM-től függetlenül), elutasítási arány és késleltetés.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

from .data import DEFAULT_DATA_DIR, Pokedex, load_pokedex
from .embed import GeminiEmbedder
from .entities import EntityIndex
from .evalset import (
    CATEGORIES,
    Question,
    build_questions,
    evidence_recall,
    predicted_names,
    prf,
)
from .ingest import get_collection, ingest_all
from .pipeline import MODES, PokeRAG
from .store import InMemoryStore, Neo4jStore


def evidence_blob(result: dict) -> str:
    ev = result["evidence"]
    return "\n".join([c["text"] for c in ev["chunks"]] + ev["facts"] + ev["lines"])


async def run_eval(
    rag: PokeRAG,
    questions: list[Question],
    modes=MODES,
    k: int = 8,
    hops: int = 3,
    sleep: float = 0.0,
    log=print,
) -> list[dict]:
    rows = []
    for qi, q in enumerate(questions, start=1):
        for mode in modes:
            try:
                res = await rag.ask(q.text, mode, k=k, hops=hops)
                error = None
            except Exception as exc:  # egy hibás hívás ne állítsa le az egész futást
                res, error = None, f"{type(exc).__name__}: {exc}"
            row = {
                "id": q.id,
                "category": q.category,
                "mode": mode,
                "question": q.text,
                "gold": sorted(q.gold),
                "error": error,
            }
            if res is not None:
                predicted = predicted_names(rag.index, res["answer"], q)
                p, r, f1 = prf(predicted, q.gold)
                row.update(
                    {
                        "answer": res["answer"],
                        "predicted": sorted(predicted),
                        "precision": p,
                        "recall": r,
                        "f1": f1,
                        "evidence_recall": evidence_recall(
                            rag.index, evidence_blob(res), q
                        ),
                        "refused": res["refused"],
                        "retrieval_s": res["timings"]["retrieval"],
                        "generation_s": res["timings"]["generation"],
                        "n_chunks": len(res["evidence"]["chunks"]),
                        "n_facts": len(res["evidence"]["facts"])
                        + len(res["evidence"]["lines"]),
                    }
                )
            rows.append(row)
            log(
                f"[{qi}/{len(questions)}] {mode:7s} {q.category:17s} "
                f"F1={row.get('f1', float('nan')):.2f}"
                + (f"  HIBA: {error}" if error else "")
            )
            if sleep:
                await asyncio.sleep(sleep)
    return rows


def _mean(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows if key in r]
    return statistics.fmean(vals) if vals else float("nan")


def summarize(rows: list[dict]) -> dict:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["error"] is None:
            groups[(r["mode"], r["category"])].append(r)
            groups[(r["mode"], "ÖSSZES")].append(r)
    summary: dict = defaultdict(dict)
    for (mode, cat), rs in groups.items():
        summary[mode][cat] = {
            "n": len(rs),
            "precision": _mean(rs, "precision"),
            "recall": _mean(rs, "recall"),
            "f1": _mean(rs, "f1"),
            "evidence_recall": _mean(rs, "evidence_recall"),
            "refused": _mean([{"x": float(r["refused"])} for r in rs], "x"),
            "retrieval_s": _mean(rs, "retrieval_s"),
            "generation_s": _mean(rs, "generation_s"),
        }
    return summary


def to_markdown(summary: dict, modes=MODES) -> str:
    modes = [m for m in modes if m in summary]
    lines = [
        "| Kategória | " + " | ".join(f"{m} F1 / ev.recall" for m in modes) + " |",
        "|---|" + "---|" * len(modes),
    ]
    for cat in (*CATEGORIES, "ÖSSZES"):
        cells = []
        for m in modes:
            s = summary[m].get(cat)
            cells.append(f"{s['f1']:.2f} / {s['evidence_recall']:.2f}" if s else "-")
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("| Mód | átl. retrieval (s) | átl. generálás (s) | elutasítás |")
    lines.append("|---|---|---|---|")
    for m in modes:
        s = summary[m]["ÖSSZES"]
        lines.append(
            f"| {m} | {s['retrieval_s']:.2f} | {s['generation_s']:.2f} | "
            f"{s['refused']:.0%} |"
        )
    return "\n".join(lines)


def save_results(rows: list[dict], summary: dict, out_dir: str, meta: dict) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = out / f"pokegraph_{stamp}"
    base.with_suffix(".json").write_text(
        json.dumps(
            {"meta": meta, "summary": summary, "rows": rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    base.with_suffix(".md").write_text(
        to_markdown(summary, meta["modes"]), encoding="utf-8"
    )
    fields = [
        "id",
        "category",
        "mode",
        "precision",
        "recall",
        "f1",
        "evidence_recall",
        "refused",
        "retrieval_s",
        "generation_s",
        "n_chunks",
        "n_facts",
        "error",
    ]
    with open(base.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return base


async def _build(args) -> tuple[PokeRAG, Pokedex]:
    from google import genai

    dex = load_pokedex(args.data_dir)
    gemini = genai.Client().aio
    if args.store == "neo4j":
        from neo4j import AsyncGraphDatabase

        password = os.environ.get("NEO4J_PASSWORD")
        if not password:
            raise SystemExit(
                "Állítsd be a NEO4J_PASSWORD környezeti változót (--store neo4j)."
            )
        driver = AsyncGraphDatabase.driver(
            os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
            auth=(os.environ.get("NEO4J_USER", "neo4j"), password),
        )
        store = Neo4jStore(driver)
    else:
        store = InMemoryStore()
    collection = get_collection(args.chroma_path)
    embedder = GeminiEmbedder(gemini, pause=1.0)
    print("Betáplálás (idempotens; a már meglévő chunkokat nem embedeli újra)...")
    print(json.dumps(await ingest_all(dex, store, collection, embedder), indent=2))
    index = EntityIndex(await store.names())
    return (
        PokeRAG(
            gemini, store, collection, embedder, index, max_distance=args.max_distance
        ),
        dex,
    )


async def main_async(args) -> None:
    rag, dex = await _build(args)
    questions = build_questions(dex, per_category=args.per_category, seed=args.seed)
    print(f"{len(questions)} kérdés x {len(args.modes)} mód")
    rows = await run_eval(
        rag, questions, modes=args.modes, k=args.k, hops=args.hops, sleep=args.sleep
    )
    summary = summarize(rows)
    meta = {
        "per_category": args.per_category,
        "seed": args.seed,
        "modes": args.modes,
        "k": args.k,
        "hops": args.hops,
        "store": args.store,
        "model": rag.model,
    }
    base = save_results(rows, summary, args.out, meta)
    print("\n" + to_markdown(summary, args.modes))
    print(f"\nMentve: {base}.json / .md / .csv")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument(
        "--chroma-path", default=os.environ.get("CHROMA_PATH", "./chroma_db")
    )
    ap.add_argument("--store", choices=["memory", "neo4j"], default="memory")
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--per-category", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--hops", type=int, default=3)
    ap.add_argument("--max-distance", type=float, default=None)
    ap.add_argument(
        "--sleep", type=float, default=0.0, help="szünet hívások között (rate limit)"
    )
    ap.add_argument("--out", default="eval_results")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
