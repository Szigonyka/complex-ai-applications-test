BATCH_SIZE = 100


def get_collection(client, name="pokedex"):
    return client.get_or_create_collection(
        name=name, metadata={"hnsw:space": "cosine"}
    )


def ingest_chunks(collection, embedder, chunks):
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        texts = [chunk.text for chunk in batch]
        collection.upsert(
            ids=[chunk.id for chunk in batch],
            documents=texts,
            embeddings=embedder.embed_documents(texts),
            metadatas=[
                {"pokemon": chunk.pokemon, "kind": chunk.kind} for chunk in batch
            ],
        )