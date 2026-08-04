"""Task 5 - Dense semantic search over the Chroma index."""
from __future__ import annotations

from .query_processing import expand_query
from .task4_chunking_indexing import get_collection, get_embedding_model


def semantic_search(query: str, top_k: int = 10) -> list[dict]:
    """Return the top cosine-similar chunks, sorted by descending similarity."""
    query = (query or "").strip()
    if not query or top_k <= 0:
        return []

    collection = get_collection()
    count = collection.count()
    if count == 0:
        return []

    model = get_embedding_model()
    vector = model.encode(expand_query(query), normalize_embeddings=True).tolist()
    raw = collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    documents = raw.get("documents", [[]])[0]
    metadatas = raw.get("metadatas", [[]])[0]
    distances = raw.get("distances", [[]])[0]
    results = [
        {
            "content": content,
            "score": float(1.0 - distance),
            "metadata": metadata or {},
            "source": "semantic",
        }
        for content, metadata, distance in zip(documents, metadatas, distances)
    ]
    return sorted(results, key=lambda item: item["score"], reverse=True)[:top_k]


if __name__ == "__main__":
    for result in semantic_search("học phí và hạn nộp", top_k=5):
        print(f"[{result['score']:.4f}] {result['content'][:100]}")
