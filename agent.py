from pydantic import BaseModel


class Chunk(BaseModel):
    """Один найденный фрагмент из векторного хранилища."""

    text: str
    chunk_id: int
    year: int
    distance: float


class RAGAgentAnswer(BaseModel):
    """Контракт ответа RAG-агента для системы оценки."""

    dataset_row_id: str | None = None
    answer: str
    retrieved_chunks: list[Chunk] | None = None


class RAGAgent:

    def __init__(self, retriever, client, model):
        self.retriever = retriever
        self.client = client
        self.model = model

    def run(
        self,
        question: str,
        dataset_row_id: str | None = None,
        verbose: bool = False
    ) -> RAGAgentAnswer:

        # Получаем чанки из Retriever
        results = self.retriever.retrieve(question)

        chunks = []
        context_parts = []

        # Формируем контекст с ограничением в 6000 символов
        for chunk in results:

            part = f"Год документа: {chunk.year}\n{chunk.text}"

            candidate = "\n\n".join(
                context_parts + [part]
            )

            if len(candidate) > 6000:
                continue

            context_parts.append(part)
            chunks.append(chunk)

        context = "\n\n".join(context_parts)

        # Системный промпт
        system_prompt = """
Ты эксперт по анализу статистических отчетов
о потребительских настроениях населения.

Твоя задача — дать точный и содержательный ответ
на вопрос пользователя на основе предоставленного
контекста.

Правила:

1. Используй только факты из контекста.
   Не используй внешние знания.

2. Перед формированием ответа проверь:
   - год и период исследования;
   - название показателя;
   - категорию респондентов;
   - числовое значение;
   - единицу измерения.

3. Не переноси числовые значения одного
   показателя на другой показатель.

4. Не путай проценты и процентные пункты,
   доли респондентов и индексы.

5. Если вопрос касается изменения показателя,
   проверь начальное и конечное значения,
   а также направление изменения.

6. Если данные представлены в виде графика
   или таблицы, используй числовое значение
   только при однозначной связи с его категорией.

7. По возможности используй формулировки
   и числовые значения непосредственно
   из предоставленного контекста.

8. Если контекст содержит только часть ответа,
   сообщи подтвержденную информацию и укажи,
   каких данных не хватает.

9. Не добавляй неподтвержденные причины,
   предположения и выводы.

10. Отвечай на русском языке, кратко,
    конкретно и по существу вопроса.
"""

        # Пользовательский промпт
        user_prompt = f"""
Контекст:
{context}

Вопрос:
{question}
"""

        # Запрос к LLM
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=0
        )

        answer = response.choices[0].message.content or ""

        if verbose:
            print("Количество чанков:", len(chunks))
            print("Размер контекста:", len(context))
            print("Ответ:", answer)

        # Возвращаем результат в формате преподавателя
        return RAGAgentAnswer(
            dataset_row_id=dataset_row_id,
            answer=answer,
            retrieved_chunks=[
                chunk.model_dump() for chunk in chunks
            ]
        )