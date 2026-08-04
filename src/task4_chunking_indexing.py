"""
Task 4 — Chunking & Indexing wrapper for compatibility.
"""

from src.task4_chunk_and_index import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSION,
    load_documents,
    split_documents,
    chunk_documents,
    build_embeddings,
    build_vector_store,
    index_documents,
    main,
)

if __name__ == "__main__":
    main()
