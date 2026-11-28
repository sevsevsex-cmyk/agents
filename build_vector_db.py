from data_preporation import prepare_chunks
from embedder import Embedder
from lance_db import LanceDB


def build_vector_db():

    # 1. Подготовка документов и чанков
    chunks = prepare_chunks(
        chunk_size=1250,
        chunk_overlap=250
    )

    print("Количество чанков:", len(chunks))

    # 2. Инициализация модели эмбеддингов
    embedder = Embedder(
        model_name="intfloat/multilingual-e5-base"
    )

    # 3. Векторизация чанков
    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    embeddings = embedder.embed_documents(texts)

    # 4. Подготовка записей для LanceDB
    records = []

    for i, (chunk, embedding) in enumerate(
        zip(chunks, embeddings)
    ):

        records.append({
            "chunk_id": i,
            "year": chunk.metadata["year"],
            "source": chunk.metadata["source"],
            "text": chunk.page_content,
            "vector": embedding
        })

    # 5. Заполнение векторной базы
    db = LanceDB()

    db.write_to_db(records)

    # 6. Проверка результата
    df = db.read_all()

    print("Векторная база успешно создана")
    print("Количество записей:", len(df))

    print("\nРаспределение по годам:")
    print(df["year"].value_counts())


if __name__ == "__main__":
    build_vector_db()