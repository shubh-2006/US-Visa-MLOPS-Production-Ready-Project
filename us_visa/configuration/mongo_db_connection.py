"""MongoDB connection for read-only ingestion."""

import logging
import os

import certifi
import pymongo

from us_visa.constants import DATABASE_NAME, MONGODB_URL_KEY

logger = logging.getLogger(__name__)


class MongoDBClient:
    client = None

    def __init__(self, database_name=DATABASE_NAME):
        if MongoDBClient.client is None:
            uri = os.getenv(MONGODB_URL_KEY)
            if not uri:
                raise RuntimeError(f"Environment variable {MONGODB_URL_KEY} is not configured.")
            client = None
            try:
                client = pymongo.MongoClient(
                    uri,
                    tlsCAFile=certifi.where(),
                    connectTimeoutMS=5_000,
                    serverSelectionTimeoutMS=10_000,
                    socketTimeoutMS=30_000,
                )
                client.admin.command("ping")
            except Exception as exc:
                if client is not None:
                    client.close()
                raise RuntimeError(
                    f"MongoDB connection failed: {type(exc).__name__}. "
                    "Check the Atlas cluster, connection settings and network access."
                ) from None
            MongoDBClient.client = client
            logger.info("MongoDB connection verified.")

        self.client = MongoDBClient.client
        self.database_name = database_name
        self.database = self.client[database_name]
