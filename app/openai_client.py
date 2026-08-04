from __future__ import annotations

from openai import OpenAI


class OpenAIService:
    def __init__(self, api_key: str, embedding_model: str, chat_model: str):
        self._client = OpenAI(api_key=api_key)
        self.embedding_model = embedding_model
        self.chat_model = chat_model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.embeddings.create(
            model=self.embedding_model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def generate_answer(self, question: str, contexts: list[str]) -> str:
        context_block = "\n\n".join(contexts)
        system_prompt = (
            "You are a retrieval-grounded assistant. Answer only from the provided context. "
            "If the context does not contain the answer, say: 'I do not know based on the provided context.'"
        )
        user_prompt = (
            f"Question:\n{question}\n\n"
            f"Context:\n{context_block}\n\n"
            "Respond with a concise answer grounded in the context."
        )

        response = self._client.responses.create(
            model=self.chat_model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
        )
        return response.output_text.strip()
