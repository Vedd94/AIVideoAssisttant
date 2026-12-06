import os 
from langchain_chroma import Chroma 
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_transcript"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name = EMBEDDING_MODEL,
        model_kwargs = {"device" : 'cpu'}
    )


def chunk_transcript(transcript: str, extra_metadata: dict | None = None) -> list[Document]:
    """Split a transcript into Documents. Shared by the app and the evaluation code
    so that the benchmark always uses the exact same chunking as production."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP
    )
    chunks = splitter.split_text(transcript)

    return [
        Document(
            page_content=chunk,
            metadata = {**(extra_metadata or {}), 'chunk_index' : i},
        )
        for i,chunk in enumerate(chunks)
    ]


def build_vector_store(
    transcript : str,
    collection_name : str = COLLECTION_NAME,
    persist_directory : str | None = CHROMA_DIR,
    embeddings = None,
)->Chroma:
    # Defaults keep the original behaviour; the extra arguments let the
    # evaluation build throw-away in-memory stores (persist_directory=None).
    print("Building vector Store")

    docs = chunk_transcript(transcript)

    embeddings = embeddings or get_embeddings()
    vector_store = Chroma.from_documents(
        documents= docs,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_directory
    )

    return vector_store



def load_vector_store() ->Chroma:
    embeddings = get_embeddings()
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function= embeddings,
        persist_directory=CHROMA_DIR
    )

    return vector_store

def get_retriever(vector_store : Chroma, k :int = 4):
    return vector_store.as_retriever(
        search_type = 'similarity',
        search_kwargs = {"k":k}
    )


