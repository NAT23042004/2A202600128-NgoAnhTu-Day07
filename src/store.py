from __future__ import annotations

import os
from typing import Any, Callable

from dotenv import load_dotenv

from .chunking import _dot
from .embeddings import _mock_embed
from .models import Document

load_dotenv()


class EmbeddingStore:
    """
    A vector store for text chunks.

    Tries to use ChromaDB if available; falls back to an in-memory store.
    The embedding_fn parameter allows injection of mock embeddings for tests.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0

        try:
            import chromadb  # noqa: F401

            # TODO: initialize chromadb client + collection
            self._use_chroma = True
            self.client = chromadb.PersistentClient(path=os.getenv("CHROMA_PERSIST_DIR", "./chroma"))
            self._collection = self.client.get_or_create_collection(
                name=self._collection_name, embedding_function=self._embedding_fn
            )
        except Exception:
            self._use_chroma = False
            self._collection = None

    def _make_record(self, doc: Document) -> dict[str, Any]:
        # TODO: build a normalized stored record for one document
        doc_embedding = self._embedding_fn(doc.content)
        if doc.id not in doc.metadata:
            doc.metadata["doc_id"] = doc.id
        return {"id": doc.id, "content": doc.content, "metadata": doc.metadata, "embeddings": doc_embedding}

    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        # TODO: run in-memory similarity search over provided records
        query_embedding = self._embedding_fn(query)

        records_score = []
        for record in records:
            doc_embedding = record.get("embeddings", {})
            if doc_embedding:
                score = _dot(a=query_embedding, b=doc_embedding)
                records_score.append({**record, "score": score})
            else:
                records_score.append({**record, "score": 0.0})

        records_score.sort(key=lambda x: x["score"], reverse=True)
        return records_score[:top_k]

    def _format_chroma_results(self, results: dict) -> list[dict]:
        """Convert Chroma's dict-of-lists format to list-of-dicts."""
        formatted = []
        if not results or not results.get("ids"):
            return []

        u_ids = results["ids"][0]
        u_docs = results["documents"][0]
        u_metas = results["metadatas"][0]
        u_dists = results.get("distances", [[0] * len(u_ids)])[0]

        for i in range(len(u_ids)):
            formatted.append(
                {
                    "id": u_ids[i],
                    "content": u_docs[i],
                    "metadata": u_metas[i],
                    "score": 1.0 - u_dists[i],  # Convert distance to a similarity score
                }
            )
        return formatted

    def add_documents(self, docs: list[Document]) -> None:
        """
        Embed each document's content and store it.

        For ChromaDB: use collection.add(ids=[...], documents=[...], embeddings=[...])
        For in-memory: append dicts to self._store
        """
        # TODO: embed each doc and add to store
        if self._use_chroma:
            # import chromadb

            # self.client = chromadb.PersistentClient(path=os.getenv("CHROMA_PERSIST_DIR", "./chroma"))
            # self._collection = self.client.create_collection(
            #     name=self._collection_name, embedding_function=self._embedding_fn
            # )
            if self._collection:
                for doc in docs:
                    self._collection.add(ids=[doc.id], documents=[doc.content])
            else:
                raise ValueError("ChromaDB collection not initialized")
        else:
            for doc in docs:
                self._store.append(self._make_record(doc=doc))

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Find the top_k most similar documents to query.

        For in-memory: compute dot product of query embedding vs all stored embeddings.
        """
        if self._use_chroma:
            if self._collection:
                # import chromadb

                # self.client = chromadb.PersistentClient(path=os.getenv("CHROMA_PERSIST_DIR", "./chroma"))
                # self._collection = self.client.create_collection(
                #     name=self._collection_name, embedding_function=self._embedding_fn
                # )

                raw_results = self._collection.query(query_texts=[query], n_results=top_k)
                return self._format_chroma_results(raw_results)
            else:
                raise ValueError("ChromaDB collection not initialized")
        else:
            return self._search_records(query=query, records=self._store, top_k=top_k)

    def get_collection_size(self) -> int:
        """Return the total number of stored chunks."""
        # TODO
        if self._use_chroma:
            # import chromadb

            # self.client = chromadb.PersistentClient(path=os.getenv("CHROMA_PERSIST_DIR", "./chroma"))
            # self._collection = self.client.create_collection(
            #     name=self._collection_name, embedding_function=self._embedding_fn
            # )

            if self._collection:
                return self._collection.count()
            else:
                raise ValueError("ChromaDB collection not initialized")
        else:
            return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        """
        Search with optional metadata pre-filtering.

        First filter stored chunks by metadata_filter, then run similarity search.
        """
        if self._use_chroma:
            if self._collection:
                # import chromadb

                # self.client = chromadb.PersistentClient(path=os.getenv("CHROMA_PERSIST_DIR", "./chroma"))
                # self._collection = self.client.create_collection(
                #     name=self._collection_name, embedding_function=self._embedding_fn
                # )
                raw_results = self._collection.query(query_texts=[query], n_results=top_k, where=metadata_filter)
                return self._format_chroma_results(raw_results)
            else:
                raise ValueError("ChromaDB collection not initialized")
        else:
            if not metadata_filter:
                return self._search_records(query=query, records=self._store, top_k=top_k)

            filtered_records = []
            for record in self._store:
                match = True
                for key, value in metadata_filter.items():
                    if key not in record["metadata"]:
                        match = False
                        break

                    if value != record["metadata"].get(key):
                        match = False
                        break

                if match:
                    filtered_records.append(record)

            return self._search_records(query=query, records=filtered_records, top_k=top_k)

    def delete_document(self, doc_id: str) -> bool:
        """
        Remove all chunks belonging to a document.

        Returns True if any chunks were removed, False otherwise.
        """
        # TODO: remove all stored chunks where metadata['doc_id'] == doc_id
        if self._use_chroma:
            if self._collection:
                # import chromadb

                # self.client = chromadb.PersistentClient(path=os.getenv("CHROMA_PERSIST_DIR", "./chroma"))
                # self._collection = self.client.create_collection(
                #     name=self._collection_name, embedding_function=self._embedding_fn
                # )
                self._collection.delete(ids=[doc_id])
            else:
                raise ValueError("ChromaDB collection not initialized")
        else:
            original_len = len(self._store)
            self._store = [rec for rec in self._store if rec["metadata"].get("doc_id") != doc_id]
            return len(self._store) < original_len
