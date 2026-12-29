"""Tudásbázis: dokumentumok darabolása, tárolása és szemantikai keresése."""
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

# Az embedding modell 128 tokent olvas el, ami magyarul nagyjából ennyi karakter.
MAX_CHUNK_CHARS = 400

# Koszinusz-távolság, a tests/test_retrieval_quality.py kérdésein kimérve.
MAX_DISTANCE = 0.65

Embedder = Callable[[list[str]], Awaitable[list[list[float]]]]


@dataclass
class Hit:
    doc_id: str
    title: str
    text: str
    distance: float


# A szám utáni pont magyarul sorszám vagy dátum ("3. fejezet"), nem mondatvég.
SENTENCE_END = re.compile(r"(?<=[!?])\s+|(?<=[^\d\s]\.)\s+|\n+")


def numbered(hits: list[Hit]) -> str:
    """A találatok a promptba, a modell a sorszámukkal hivatkozik rájuk."""
    return "\n".join(f"[{i}] {hit.title}: {hit.text}" for i, hit in enumerate(hits, 1))


def split_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Mondathatáron darabol; a túl hosszú mondatot szavanként, végül karakterenként vágja."""
    pieces = []
    for sentence in SENTENCE_END.split(text.strip()):
        if len(sentence) <= max_chars:
            pieces.append(sentence)
            continue
        for word in sentence.split():
            pieces.extend(word[i:i + max_chars]
                          for i in range(0, len(word), max_chars))

    chunks: list[str] = []
    for piece in filter(None, pieces):
        if chunks and len(chunks[-1]) + 1 + len(piece) <= max_chars:
            chunks[-1] += " " + piece
        else:
            chunks.append(piece)
    return chunks


async def add_document(
    collection, embed: Embedder, title: str, text: str
) -> tuple[str, int]:
    """Visszaadja a dokumentum azonosítóját és a darabok számát."""
    chunks = split_text(text)
    doc_id = str(uuid.uuid4())
    collection.add(
        ids=[f"{doc_id}:{i}" for i in range(len(chunks))],
        documents=chunks,
        # A címmel együtt vektorizálunk, így a rövid szövegek is jobban megtalálhatók.
        embeddings=await embed([f"{title}. {chunk}" for chunk in chunks]),
        metadatas=[{"doc_id": doc_id, "title": title, "chunk": i}
                   for i in range(len(chunks))],
    )
    return doc_id, len(chunks)


async def search(
    collection, embed: Embedder, queries: list[str], limit: int = 3
) -> list[Hit]:
    """Több megfogalmazással keres, és darabonként a legjobb találatot tartja meg."""
    queries = [query for query in queries if query.strip()]
    if not queries or collection.count() == 0:
        return []

    results = collection.query(
        query_embeddings=await embed(queries),
        n_results=limit,
        include=["documents", "metadatas", "distances"],
    )

    best: dict[str, Hit] = {}
    for ids, texts, metadatas, distances in zip(
        results["ids"], results["documents"], results["metadatas"], results["distances"]
    ):
        for chunk_id, text, metadata, distance in zip(ids, texts, metadatas, distances):
            if distance > MAX_DISTANCE:
                continue
            if chunk_id not in best or distance < best[chunk_id].distance:
                best[chunk_id] = Hit(
                    metadata["doc_id"], metadata["title"], text, distance)

    return sorted(best.values(), key=lambda hit: hit.distance)[:limit]
