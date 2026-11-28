import pymupdf
import re
from pathlib import Path
from chunking import semantic_chunking



def extract_text(pdf_path):

    with pymupdf.open(pdf_path) as doc:
        pages = [
            page.get_text()
            for page in doc
        ]

    return "\n\n".join(pages)


def fix_encoding(text):

    def replace_match(match):

        original = match.group(0)

        try:
            decoded = original.encode(
                "latin-1"
            ).decode("cp1251")

            if re.search(r"[А-Яа-яЁё]", decoded):
                return decoded

        except UnicodeError:
            pass

        return original

    return re.sub(
        r"[\u00C0-\u00FF]+",
        replace_match,
        text
)


def clean_text(text):

    # Исправляем кодировку
    text = fix_encoding(text)

    # Убираем переносы внутри слов
    text = re.sub(
        r"(?<=\w)-\s*\n\s*(?=\w)",
        "",
        text
    )

    # Убираем лишние пробелы
    text = re.sub(r"[ \t]+", " ", text)

    # Убираем лишние пустые строки
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def load_documents(data_dir=None):

    if data_dir is None:
        data_dir = (
            Path(__file__).resolve().parent
            / "dataset"
        )

    data_dir = Path(data_dir)

    files = {
        2019: "Potrebitelskie_ozhidaniya_2_2019.pdf",
        2025: "Consumer_sentiment_2Q2025.pdf"
    }

    documents = []

    for year, filename in files.items():

        text = extract_text(data_dir / filename)
        text = clean_text(text)
        

        documents.append({
            "text": text,
            "year": year,
            "source": filename
        })

    return documents


def prepare_chunks(
    chunk_size=1250,
    chunk_overlap=250
):
    documents = load_documents()

    all_chunks = []

    for doc in documents:

        chunks = semantic_chunking(
            text=doc["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            metadata={
                "year": doc["year"],
                "source": doc["source"]
            }
        )

        for chunk in chunks:

            prefix = (
                f"Источник: {doc['source']}\n"
                f"Год публикации отчёта: {doc['year']}\n\n"
            )

            chunk.page_content = (
                prefix + chunk.page_content
            )

        all_chunks.extend(chunks)

    return all_chunks