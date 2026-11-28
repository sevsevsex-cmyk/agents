from sentence_transformers import SentenceTransformer


class Embedder:

    def __init__(
        self,
        model_name="intfloat/multilingual-e5-base"
    ):
        self.model = SentenceTransformer(model_name)

        self.dimension = (
            self.model.get_embedding_dimension()
        )

    # Создание эмбеддингов документов
    def embed_documents(self, texts):

        passages = [
            "passage: " + text
            for text in texts
        ]

        embeddings = self.model.encode(
            passages,
            normalize_embeddings=True,
            batch_size=16,
            show_progress_bar=True
        )

        return embeddings.tolist()

    # Создание эмбеддинга вопроса
    def embed_query(self, query):

        embedding = self.model.encode(
            "query: " + query,
            normalize_embeddings=True
        )

        return embedding.tolist()