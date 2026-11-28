import re

from embedder import Embedder
from lance_db import LanceDB
from agent import Chunk


class Retriever:

    def __init__(
        self,
        embedder=None,
        db=None,
        reranker=None,
        top_k=1,
        candidate_k=10,
        max_context_chars=6000
    ):
        self.embedder = (
            embedder if embedder is not None
            else Embedder()
        )

        self.db = (
            db if db is not None
            else LanceDB()
        )

        self.reranker = reranker
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.max_context_chars = max_context_chars

    def extract_year(self, query):

        years = set(
            re.findall(r"\b(?:2019|2025)\b", query)
        )

        if len(years) == 1:
            return int(next(iter(years)))

        return None

    def retrieve(self, query: str) -> list[Chunk]:

        year = self.extract_year(query)

        query_vector = self.embedder.embed_query(query)

        # Получаем кандидатов из векторной базы
        results = self.db.read_from_db(
            query_vector=query_vector,
            top_k=(
                self.candidate_k
                if self.reranker is not None
                else self.top_k
            ),
            year=year
        )

        # Переранжируем кандидатов
        if self.reranker is not None:

            results = self.reranker.rerank(
                query=query,
                results=results,
                top_k=self.top_k
            )

        chunks = []
        total_chars = 0

        for result in results:

            text = result["text"]

            if total_chars + len(text) > self.max_context_chars:
                break

            chunk = Chunk(
                text=text,
                chunk_id=result["chunk_id"],
                year=result["year"],
                distance=float(result["_distance"])
            )

            chunks.append(chunk)
            total_chars += len(text)

        return chunks