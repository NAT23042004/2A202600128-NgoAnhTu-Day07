# fast_benchmarks.py
import os
from pathlib import Path

from dotenv import load_dotenv

from main import load_documents_from_files
from src.agent import KnowledgeBaseAgent
from src.chunking import RecursiveChunker
from src.embeddings import (
    EMBEDDING_PROVIDER_ENV,
    LOCAL_EMBEDDING_MODEL,
    OPENAI_EMBEDDING_MODEL,
    LocalEmbedder,
    OpenAIEmbedder,
    _mock_embed,
)
from src.models import Document
from src.store import EmbeddingStore


def get_embedder():
    load_dotenv(override=False)
    provider = os.getenv(EMBEDDING_PROVIDER_ENV, "mock").strip().lower()
    if provider == "local":
        return LocalEmbedder(model_name=os.getenv("LOCAL_EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL))
    elif provider == "openai":
        return OpenAIEmbedder(model_name=os.getenv("OPENAI_EMBEDDING_MODEL", OPENAI_EMBEDDING_MODEL))
    return _mock_embed


def run_fast_benchmark():
    # 1. Khởi tạo
    embedder = get_embedder()
    store = EmbeddingStore(collection_name="manual_test_store", embedding_fn=embedder)

    # 2. Chỉ nạp dữ liệu nếu store đang trống (Tiết kiệm thời gian)
    if store.get_collection_size() == 0:
        print("Database empty. Loading documents...")
        sample_files = [str(f) for f in Path("data").iterdir() if f.is_file() and f.suffix.lower() in {".txt", ".md"}]
        docs = load_documents_from_files(sample_files)

        chunker = RecursiveChunker(chunk_size=400)
        chunked_docs = []
        for doc in docs:
            text_chunks = chunker.chunk(doc.content)
            for i, chunk_text in enumerate(text_chunks):
                chunked_docs.append(
                    Document(
                        id=f"{doc.id}_chunk_{i}",
                        content=chunk_text,
                        metadata={**doc.metadata, "doc_id": doc.id, "chunk_index": i},
                    )
                )

        store.add_documents(chunked_docs)
        print(f"Stored {store.get_collection_size()} chunks.")
    else:
        print(f"Using existing ChromaDB with {store.get_collection_size()} chunks.")

    # 3. Chạy câu hỏi
    agent = KnowledgeBaseAgent(store=store, llm_fn=lambda x: "[DEMO LLM] Answer for testing")
    queries = [
        "Trong Chí Phèo, nhân vật Chí Phèo mở đầu truyện bằng hành động gì?",
        "Trong truyện Một bữa no, bà lão sống bằng cách nào khi tuổi già sức yếu?",
        "Trong truyện Quét nhà, vì sao cha mẹ của Hồng hay cáu gắt trong giai đoạn khó khăn?",
        "Trong truyện Trăng sáng, Điền thay đổi quan niệm nghệ thuật như thế nào?",
        "Trong truyện Tư cách mõ, Lộ bị biến đổi tính cách do những tác động xã hội nào?",
    ]

    print("\n| # | Query | Top-1 Chunk Preview | Score |")
    print("|---|-------|---------------------|-------|")
    for i, q in enumerate(queries, 1):
        results = store.search(q, top_k=1)
        if results:
            res = results[0]
            preview = res["content"][:50].replace("\n", " ") + "..."
            print(f"| {i} | {q[:30]}... | {preview} | {res['score']:.4f} |")


if __name__ == "__main__":
    run_fast_benchmark()
