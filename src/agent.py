from typing import Callable

from .store import EmbeddingStore


class KnowledgeBaseAgent:
    """
    An agent that answers questions using a vector knowledge base.

    Retrieval-augmented generation (RAG) pattern:
        1. Retrieve top-k relevant chunks from the store.
        2. Build a prompt with the chunks as context.
        3. Call the LLM to generate an answer.
    """

    def __init__(self, store: EmbeddingStore, llm_fn: Callable[[str], str]) -> None:
        # TODO: store references to store and llm_fn
        self.store = store
        self.llm_fn = llm_fn

    def answer(self, question: str, top_k: int = 3) -> str:
        # TODO: retrieve chunks, build prompt, call llm_fn
        chunks = self.store.search(query=question, top_k=top_k)

        retrieve_result = "\n---\n".join([r["content"] for r in chunks])
        SYSTEM_PROMPT = """
        Use the following pieces of context to answer the question at the end. 
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        """

        prompt = f"""
        SYSTEM_PROMPT:
        {SYSTEM_PROMPT}
        
        Context:
        {retrieve_result}

        Question: {question}
        Answer:
        """

        return self.llm_fn(prompt)
