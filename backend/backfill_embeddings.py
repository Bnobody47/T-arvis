"""Standalone CLI to backfill local embeddings for already-uploaded documents."""

from __future__ import annotations

import ai_service
import config
import db


def main() -> int:
    if not config.is_hybrid_search_enabled():
        print("Hybrid search is not enabled (set SEARCH_MODE=ai and ENABLE_HYBRID_SEARCH=true).")
        return 1

    db.init_db()
    model = config.EMBEDDING_MODEL
    total_indexed = 0

    while True:
        missing = db.get_unembedded_chunks(model, limit=config.EMBEDDING_BATCH_SIZE * 4)
        if not missing:
            break
        texts = [str(row["content"]) for row in missing]
        vectors = ai_service.generate_embeddings(texts, is_query=False)
        pairs = [(int(row["id"]), vec) for row, vec in zip(missing, vectors)]
        count = db.save_chunk_embeddings(pairs, model_name=model)
        total_indexed += count
        print(f"Indexed {total_indexed} chunk(s) with {model}...")

    stats = db.get_embedding_stats(model)
    print(
        f"Done! {stats['embedded_chunks']}/{stats['total_chunks']} chunks indexed "
        f"with model '{stats['model']}'."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

