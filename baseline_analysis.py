
from src.chunking import ChunkingStrategyComparator
from pathlib import Path
import os
from dotenv import load_dotenv

def run_comparison():
    comparator = ChunkingStrategyComparator()
    files = ["data/chi_pheo.txt", "data/1_bua_no.txt", "data/quet_nha.txt", "data/trang_sang.txt", "data/tu_cach_mo.txt"]
    
    for file_path in files:
        path = Path(file_path)
        if not path.exists():
            print(f"File {file_path} not found.")
            continue
        
        text = path.read_text(encoding="utf-8")
        print(f"\n--- Comparison for {file_path} ---")
        results = comparator.compare(text, chunk_size=500)
        for strategy, stats in results.items():
            print(f"Strategy: {strategy}")
            print(f"  Count: {stats['count']}")
            print(f"  Avg Length: {stats['avg_length']:.2f}")

def count_characters():
    files = ["data/chi_pheo.txt", "data/1_bua_no.txt", "data/quet_nha.txt", "data/trang_sang.txt", "data/tu_cach_mo.txt"]
    print("\n--- Document Character Counts ---")
    for file_path in files:
        path = Path(file_path)
        if path.exists():
            text = path.read_text(encoding="utf-8")
            print(f"{file_path}: {len(text)} characters")
        else:
            print(f"{file_path}: Not found")

def run_similarity_test():
    from src.chunking import compute_similarity
    from src.embeddings import (
        EMBEDDING_PROVIDER_ENV,
        LOCAL_EMBEDDING_MODEL,
        OPENAI_EMBEDDING_MODEL,
        LocalEmbedder,
        OpenAIEmbedder,
        _mock_embed,
    )
    
    load_dotenv(override=False)
    provider = os.getenv(EMBEDDING_PROVIDER_ENV, "mock").strip().lower()
    
    if provider == "local":
        try:
            embedder = LocalEmbedder(model_name=os.getenv("LOCAL_EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL))
        except Exception:
            embedder = _mock_embed
    elif provider == "openai":
        try:
            embedder = OpenAIEmbedder(model_name=os.getenv("OPENAI_EMBEDDING_MODEL", OPENAI_EMBEDDING_MODEL))
        except Exception:
            embedder = _mock_embed
    else:
        embedder = _mock_embed

    print(f"\nEmbedding backend for similarity: {getattr(embedder, '_backend_name', embedder.__class__.__name__)}")
    
    pairs = [
        ("Con mèo đang ngủ trên sofa", "Mèo con nằm nghỉ trên ghế bành"),
        ("Hôm nay trời nắng đẹp", "Cơn mưa tầm tã kéo dài cả ngày"),
        ("Học lập trình Python rất thú vị", "Python là một ngôn ngữ lập trình mạnh mẽ"),
        ("Tôi thích ăn phở bò", "Thủ đô của Việt Nam là Hà Nội"),
        ("Ai là tác giả của truyện Chí Phèo?", "Nam Cao viết tác phẩm Chí Phèo vào năm 1941")
    ]
    
    print("\n--- Similarity Predictions ---")
    for s1, s2 in pairs:
        v1 = embedder(s1)
        v2 = embedder(s2)
        sim = compute_similarity(v1, v2)
        print(f"A: {s1}")
        print(f"B: {s2}")
        print(f"Score: {sim:.4f}")

if __name__ == "__main__":
    count_characters()
    run_comparison()
    run_similarity_test()
