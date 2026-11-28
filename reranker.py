from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(
        self,
        model_name="BAAI/bge-reranker-v2-m3"
    ):
        self.model = CrossEncoder(model_name)

    def rerank(self, query, results, top_k=1):

        if not results:
            return []

        pairs = [
            [query, result["text"]]
            for result in results
        ]

        scores = self.model.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False
        )

        ranked_results = sorted(
            zip(results, scores),
            key=lambda item: float(item[1]),
            reverse=True
        )

        return [
            result
            for result, score in ranked_results[:top_k]
        ]