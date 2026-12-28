"""Read the historical dataset from a MongoDB collection."""

import pandas as pd

from us_visa.constants import DATABASE_NAME


class USvisaData:
    def __init__(self):
        # Import lazily so CSV checks do not require pymongo or Atlas credentials.
        from us_visa.configuration.mongo_db_connection import MongoDBClient

        self.mongo_client = MongoDBClient(database_name=DATABASE_NAME)

    def export_collection_as_dataframe(self, collection_name: str, database_name: str | None = None) -> pd.DataFrame:
        db = self.mongo_client.database if database_name is None else self.mongo_client.client[database_name]
        try:
            cursor = db[collection_name].find({}, {"_id": 0}).batch_size(1000).max_time_ms(30_000)
            with cursor:
                return pd.DataFrame(list(cursor))
        except Exception as exc:
            raise RuntimeError(f"MongoDB dataset read failed: {type(exc).__name__}.") from None
