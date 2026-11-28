import lancedb
import pyarrow as pa
from pathlib import Path


class LanceDB:

    def __init__(
        self,
        db_path=None,
        table_name="chunks",
        dimension=768
    ):

        if db_path is None:
            db_path = (
            Path(__file__).resolve().parent
            / "vector_db_exp9"
    )

        self.db = lancedb.connect(str(db_path))
        self.table_name = table_name

        # Описываем структуру таблицы
        self.schema = pa.schema([
            pa.field("chunk_id", pa.int64()),
            pa.field("year", pa.int64()),
            pa.field("source", pa.string()),
            pa.field("text", pa.string()),
            pa.field(
                "vector",
                pa.list_(pa.float32(), dimension)
            )
        ])

    # Запись данных в базу
    def write_to_db(self, records):

        self.table = self.db.create_table(
            self.table_name,
            data=records,
            schema=self.schema,
            mode="overwrite"
        )

    # Векторный поиск
    def read_from_db(
        self,
        query_vector,
        top_k=5,
        year=None
        ):
        table = self.db.open_table(self.table_name)

        search = table.search(query_vector).metric("cosine")

        if year is not None:
            search = search.where(
                f"year = {int(year)}",
                prefilter=True
        )

        return search.limit(top_k).to_list()

    # Чтение всех записей
    def read_all(self):

        table = self.db.open_table(self.table_name)

        return (
        table.search()
        .limit(table.count_rows())
        .to_pandas()
    )