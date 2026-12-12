import asyncio
import os
from functools import lru_cache

from dotenv import load_dotenv
from astrapy.exceptions.data_api_exceptions import DataAPIException
from langchain_astradb import AstraDBVectorStore
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

RETRIEVAL_COUNT = 6
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L12-v2"


class MovieRetrievalError(RuntimeError):
    """Raised when movie documents cannot be retrieved."""


class MovieRetrievalConfigurationError(MovieRetrievalError):
    """Raised when the movie vector store is not configured."""


@lru_cache(maxsize=1)
def _get_movie_retriever():
    api_endpoint = os.getenv("ASTRA_DB_API_ENDPOINT")
    token = os.getenv("ASTRA_DB_TOKEN")
    missing = [
        name
        for name, value in (
            ("ASTRA_DB_API_ENDPOINT", api_endpoint),
            ("ASTRA_DB_TOKEN", token),
        )
        if not value
    ]
    if missing:
        raise MovieRetrievalConfigurationError(
            f"Missing required movie retrieval settings: {', '.join(missing)}."
        )

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    try:
        vector_store = AstraDBVectorStore(
            embedding=embeddings,
            api_endpoint=api_endpoint,
            collection_name="moviesdb",
            token=token,
            namespace=None,
        )
    except DataAPIException as exc:
        raise MovieRetrievalError(
            "AstraDB could not initialize the movie collection."
        ) from exc
    return vector_store.as_retriever(search_kwargs={"k": RETRIEVAL_COUNT})


async def retrieve_movie_documents(query: str) -> list[Document]:
    retriever = await asyncio.to_thread(_get_movie_retriever)
    try:
        return await asyncio.to_thread(retriever.invoke, query)
    except DataAPIException as exc:
        raise MovieRetrievalError(
            "AstraDB could not retrieve movie documents."
        ) from exc
